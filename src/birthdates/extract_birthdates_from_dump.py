import bz2
import os
import time
import orjson
import polars as pl
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Queue, Process
import queue

# ── Config ─────────────────────────────────────────────────────────────────────
INPUT_FILE    = "data/latest-all.json.bz2" # from https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2
OUTPUT_DIR    = "data/wikidata_birthdates_parts"
PROGRESS_FILE = "data/wikidata_birthdates_parts/progress.json"

# On Ryzen 9 5900HX (16 logical): 14 workers leaves 1 for reader, 1 for writer
NUM_WORKERS   = 14
READER_BATCH  = 10_000    # raw lines per chunk sent to workers (tune up if workers starve)
PARQUET_ROWS  = 50_000   # output rows per parquet file

PARQUET_SCHEMA = {
    "qid":        pl.Utf8,
    "full_name":  pl.Utf8,
    "first_name": pl.Utf8,
    "last_name":  pl.Utf8,
    "birth_date": pl.Utf8,
    "precision":  pl.Int32,
    "gender_qid": pl.List(pl.Utf8),
}

SENTINEL = None   # signals workers to shut down

# ── Entity extraction (runs inside worker processes) ───────────────────────────

def is_human(claims: dict) -> bool:
    for claim in claims.get("P31", []):
        try:
            if claim["mainsnak"]["datavalue"]["value"]["id"] == "Q5":
                return True
        except (KeyError, TypeError):
            continue
    return False


def split_name(full_name: str) -> tuple[str, str]:
    parts = full_name.strip().split(" ", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else (parts[0], "")


def best_claims(claim_list: list) -> list:
    """Return preferred-rank claims, or all normal-rank if none preferred."""
    preferred = [c for c in claim_list if c.get("rank") == "preferred"]
    if preferred:
        return preferred
    return [c for c in claim_list if c.get("rank") != "deprecated"]


def extract_entity(entity: dict) -> list[dict] | None:
    qid    = entity.get("id")
    claims = entity.get("claims", {})

    if not is_human(claims):
        return None

    full_name  = entity.get("labels", {}).get("en", {}).get("value", "")
    first_name, last_name = split_name(full_name) if full_name else ("", "")

    birth_entries = []
    for claim in best_claims(claims.get("P569", [])):
        # skip deprecated claims
        if claim.get("rank") == "deprecated":
            continue
        try:
            value = claim["mainsnak"]["datavalue"]["value"]
            birth_entries.append({
                "time":      value["time"],
                "precision": value["precision"],
            })
        except (KeyError, TypeError):
            continue

    if not birth_entries:
        return None

    genders = []
    for claim in claims.get("P21", []):
        try:
            genders.append(claim["mainsnak"]["datavalue"]["value"]["id"])
        except (KeyError, TypeError):
            continue

    return [
        {
            "qid":        qid,
            "full_name":  full_name,
            "first_name": first_name,
            "last_name":  last_name,
            "birth_date": entry["time"],
            "precision":  entry["precision"],
            "gender_qid": genders,
        }
        for entry in birth_entries
    ]


# ── Worker process ─────────────────────────────────────────────────────────────

def worker(in_q: Queue, out_q: Queue, worker_id: int):
    """
    Reads batches of raw JSON bytes from in_q.
    Parses + extracts entities, sends extracted rows to out_q.
    Terminates on SENTINEL.
    """
    while True:
        batch = in_q.get()
        if batch is SENTINEL:
            out_q.put(SENTINEL)   # propagate shutdown to writer
            break

        rows = []
        for raw_line in batch:
            try:
                entity = orjson.loads(raw_line)
                result = extract_entity(entity)
                if result:
                    rows.extend(result)
            except Exception:
                continue

        if rows:
            out_q.put(rows)


# ── Reader (main thread) ───────────────────────────────────────────────────────

def reader(in_q: Queue, skip_lines: int = 0) -> int:
    """
    Streams the bz2 file, pre-filters with b'"P569"', and feeds
    batches of raw lines into in_q. Returns total lines read.
    """
    lines_read = 0
    batch = []

    with bz2.open(INPUT_FILE, "rb") as f:

        # Fast-skip already-processed lines (no JSON parsing)
        if skip_lines > 0:
            print(f"Fast-skipping {skip_lines:,} lines (no parsing)...")
            t0 = time.time()
            for i in range(skip_lines):
                f.readline()
                if (i + 1) % 5_000_000 == 0:
                    print(f"  Skipped {(i+1)/1e6:.1f}M lines in {(time.time()-t0)/60:.1f}min")
            print(f"Skip done. Resuming from line {skip_lines:,}.")

        for line in f:
            lines_read += 1
            line = line.strip()

            if line in (b"[", b"]") or not line:
                continue

            # Pre-filter: only lines with a birthdate claim reach workers
            if b'"P569"' not in line:
                continue

            if line.endswith(b","):
                line = line[:-1]

            batch.append(line)
            if len(batch) >= READER_BATCH:
                in_q.put(batch)
                batch = []

    if batch:
        in_q.put(batch)

    # Send one SENTINEL per worker
    for _ in range(NUM_WORKERS):
        in_q.put(SENTINEL)

    return lines_read


# ── Writer (main thread) ───────────────────────────────────────────────────────

def writer(out_q: Queue, parts_written_start: int, rows_written_start: int) -> tuple[int, int]:
    """
    Collects rows from out_q, writes parquet parts.
    Terminates after receiving NUM_WORKERS SENTINELs.
    Returns (parts_written, rows_written).
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sentinels_seen = 0
    accumulator   = []
    parts_written = parts_written_start
    rows_written  = rows_written_start

    pbar = tqdm(desc="Rows extracted", unit="row", initial=rows_written_start)

    while sentinels_seen < NUM_WORKERS:
        try:
            item = out_q.get(timeout=5)
        except queue.Empty:
            continue

        if item is SENTINEL:
            sentinels_seen += 1
            continue

        accumulator.extend(item)
        pbar.update(len(item))

        if len(accumulator) >= PARQUET_ROWS:
            _write_part(accumulator[:PARQUET_ROWS], parts_written)
            parts_written += 1
            rows_written  += PARQUET_ROWS
            accumulator    = accumulator[PARQUET_ROWS:]
            _save_progress(0, parts_written, rows_written)  # lines_read updated after

    # Final flush
    if accumulator:
        _write_part(accumulator, parts_written)
        parts_written += 1
        rows_written  += len(accumulator)

    pbar.close()
    return parts_written, rows_written


def _write_part(rows: list[dict], part_idx: int):
    path = os.path.join(OUTPUT_DIR, f"part_{part_idx:05d}.parquet")
    pl.DataFrame(rows, schema=PARQUET_SCHEMA).write_parquet(path)


# ── Progress helpers ───────────────────────────────────────────────────────────

def _load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "rb") as f:
            return orjson.loads(f.read())
    return {"lines_read": 0, "parts_written": 0, "rows_written": 0}


def _save_progress(lines_read: int, parts_written: int, rows_written: int):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(PROGRESS_FILE, "wb") as f:
        f.write(orjson.dumps({
            "lines_read":    lines_read,
            "parts_written": parts_written,
            "rows_written":  rows_written,
        }))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    progress = _load_progress()
    skip_lines    = progress["lines_read"]
    parts_written = progress["parts_written"]
    rows_written  = progress["rows_written"]

    if skip_lines > 0:
        print(f"=== RESUMING: line {skip_lines:,} | parts {parts_written} | rows {rows_written:,} ===")
    else:
        print(f"=== STARTING FRESH | workers: {NUM_WORKERS} | reader batch: {READER_BATCH} ===")

    # Queues: bound them to avoid unbounded memory growth
    in_q  = Queue(maxsize=NUM_WORKERS * 4)   # reader → workers
    out_q = Queue(maxsize=NUM_WORKERS * 8)   # workers → writer

    # Start worker processes
    workers = []
    for i in range(NUM_WORKERS):
        p = Process(target=worker, args=(in_q, out_q, i), daemon=True)
        p.start()
        workers.append(p)

    t_start = time.time()

    # Writer runs in main thread (needs to own parquet writes safely)
    # Reader runs in a separate thread so it doesn't block the writer
    import threading
    lines_read_ref = [0]

    def _reader_thread():
        lines_read_ref[0] = reader(in_q, skip_lines=skip_lines)

    rt = threading.Thread(target=_reader_thread, daemon=True)
    rt.start()

    parts_written, rows_written = writer(out_q, parts_written, rows_written)

    rt.join()
    for p in workers:
        p.join()

    total_lines = skip_lines + lines_read_ref[0]
    _save_progress(total_lines, parts_written, rows_written)

    elapsed = time.time() - t_start
    print(f"\nDone.")
    print(f"  Rows    : {rows_written:,}")
    print(f"  Parts   : {parts_written}")
    print(f"  Lines   : {total_lines/1e6:.1f}M")
    print(f"  Elapsed : {elapsed/3600:.2f}h  ({elapsed/60:.0f}min)")
    print(f"  Output  : {OUTPUT_DIR}/")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)   # safe on Windows + Linux
    main()