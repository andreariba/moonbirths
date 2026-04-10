import bz2
import os
import orjson
import polars as pl
from tqdm import tqdm
import uuid

# https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2
INPUT_FILE = "data/latest-all.json.bz2"
OUTPUT_DIR = "data/wikidata_birthdates_parts"

BATCH_SIZE = 50_000

# Wikidata date precision codes
# 9 = year, 10 = month, 11 = day
# https://www.wikidata.org/wiki/Help:Dates#Precision


def is_human(claims: dict) -> bool:
    for claim in claims.get("P31", []):
        try:
            if claim["mainsnak"]["datavalue"]["value"]["id"] == "Q5":
                return True
        except (KeyError, TypeError):
            continue
    return False


def split_name(full_name: str) -> tuple[str, str]:
    """
    Best-effort split of a full name into first / last.
    Wikidata English labels are free-form (e.g. 'Leonardo da Vinci',
    'Cher', '毛泽东') so this is intentionally naive:
      - single token  → first_name=token, last_name=""
      - multiple tokens → first_name=first token, last_name=everything else
    For a moon-phase analysis this is good enough; a proper name parser
    (e.g. `nameparser` library) can be swapped in later if needed.
    """
    parts = full_name.strip().split(" ", 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def extract_entity(entity: dict) -> list[dict] | None:
    qid    = entity.get("id")
    claims = entity.get("claims", {})

    if not is_human(claims):
        return None

    # ── Name (English label) ──────────────────────────────────────────────
    full_name  = entity.get("labels", {}).get("en", {}).get("value", "")
    first_name, last_name = split_name(full_name) if full_name else ("", "")

    # ── Birthdates (P569) — store time string + precision ─────────────────
    birth_entries = []
    for claim in claims.get("P569", []):
        try:
            value = claim["mainsnak"]["datavalue"]["value"]
            birth_entries.append({
                "time":      value["time"],       # e.g. "+1952-03-11T00:00:00Z"
                "precision": value["precision"],  # 11=day, 10=month, 9=year
            })
        except (KeyError, TypeError):
            continue

    if not birth_entries:
        return None

    # ── Gender (P21) ──────────────────────────────────────────────────────
    genders = []
    for claim in claims.get("P21", []):
        try:
            genders.append(claim["mainsnak"]["datavalue"]["value"]["id"])
        except (KeyError, TypeError):
            continue

    # ── One row per birth entry ───────────────────────────────────────────
    rows = []
    for entry in birth_entries:
        rows.append({
            "qid":        qid,
            "full_name":  full_name,
            "first_name": first_name,
            "last_name":  last_name,
            "birth_date": entry["time"],
            "precision":  entry["precision"],
            "gender_qid": genders,        # kept as list; decoded in post-processing
        })

    return rows


def stream_wikidata():
    """Generator over raw Wikidata entity dicts from the bz2 dump."""
    with bz2.open(INPUT_FILE, "rb") as f:
        for line in f:
            line = line.strip()
            if line in (b"[", b"]"):
                continue
            if line.endswith(b","):
                line = line[:-1]
            try:
                yield orjson.loads(line)
            except Exception:
                continue


def write_batch(batch: list[dict]):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = f"{OUTPUT_DIR}/part_{uuid.uuid4().hex}.parquet"
    schema = {
        "qid":        pl.Utf8,
        "full_name":  pl.Utf8,
        "first_name": pl.Utf8,
        "last_name":  pl.Utf8,
        "birth_date": pl.Utf8,
        "precision":  pl.Int32,
        "gender_qid": pl.List(pl.Utf8),
    }
    pl.DataFrame(batch, schema=schema).write_parquet(path)


def main():
    batch = []
    total = 0

    for entity in tqdm(stream_wikidata(), desc="Processing entities"):
        rows = extract_entity(entity)
        if rows:
            batch.extend(rows)

        if len(batch) >= BATCH_SIZE:
            write_batch(batch)
            total += len(batch)
            print(f"Written {total:,} rows")
            batch.clear()

    if batch:
        write_batch(batch)
        total += len(batch)

    print(f"Done. Total rows: {total:,}")


if __name__ == "__main__":
    main()
