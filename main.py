import os
import glob
import multiprocessing as mp
from datetime import date

import numpy as np
import polars as pl
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks

from src.moonphase.moonphase import get_accurate_moon_phase

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = "data/wikidata_birthdates_parts"
OUTPUT_DIR = "output"

# ── Gender mapping ─────────────────────────────────────────────────────────────
GENDER_MAP = {
    "Q6581097": "male",
    "Q6581072": "female",
    "Q1052281": "transgender female",
    "Q2449503": "transgender male",
    "Q1097630": "intersex",
}

# ── FFT config ─────────────────────────────────────────────────────────────────
NBINS = 100
PERIODS = [
    (1800, 1849, "#3f37c9"),
    (1850, 1899, "#4895ef"),
    (1900, 1949, "#4cc9f0"),
    (1950, 1999, "#7209b7"),
]


def has_parquet_data() -> bool:
    """Check if there are parquet files in the data directory."""
    return len(glob.glob(os.path.join(DATA_DIR, "*.parquet"))) > 0


def run_extraction():
    """Run the Wikidata birthdates extraction pipeline."""
    from src.birthdates.extract_birthdates_from_dump import main as extract_main
    mp.set_start_method("spawn", force=True)
    extract_main()


def load_and_clean() -> pl.DataFrame:
    """Load parquet parts and clean to day-precision records."""
    df = (
        pl.scan_parquet(f"{DATA_DIR}/*.parquet")
        .filter(pl.col("precision") == 11)
        .with_columns(
            pl.col("gender_qid")
              .list.first()
              .replace(GENDER_MAP, default="other")
              .alias("gender"),
            pl.col("birth_date")
              .str.replace(r"^\+", "")
              .str.slice(0, 10)
              .str.to_date(format="%Y-%m-%d", strict=False)
              .alias("birth_date"),
        )
        .select(["qid", "full_name", "first_name", "last_name",
                  "birth_date", "gender"])
        .sort("birth_date")
        .collect()
    )
    print(f"Day-precision humans: {df.height:,}")
    return df


def compute_moon_phases(df: pl.DataFrame) -> pl.DataFrame:
    """Attach lunar cycle data to each birth record."""
    EPHEM_MIN_YEAR = 1
    EPHEM_MAX_YEAR = 2025

    moon_schema = pl.Struct([
        pl.Field("cycle_progress", pl.Float64),
        pl.Field("illumination_percent", pl.Float64),
    ])

    df_moon = (
        df
        .filter(pl.col("birth_date").is_not_null())
        .filter(pl.col("birth_date").dt.year().is_between(EPHEM_MIN_YEAR, EPHEM_MAX_YEAR))
        .filter(pl.col("birth_date") < date(2026, 1, 1))
        .with_columns(
            pl.col("birth_date").map_elements(
                get_accurate_moon_phase,
                return_dtype=moon_schema,
            ).alias("moon_data")
        )
        .unnest("moon_data")
    )
    print(f"Records with moon data: {df_moon.height:,}")
    return df_moon


# ── Figures ────────────────────────────────────────────────────────────────────

def plot_births_by_year(df: pl.DataFrame):
    agg_df = (
        df.filter(pl.col("birth_date") < date(2026, 1, 1))
        .with_columns(pl.col("birth_date").dt.year().alias("birth_year"))
        .group_by("birth_year")
        .agg(pl.col("qid").len().alias("n"))
        .sort("birth_year")
    )

    fig = px.bar(
        agg_df, x="birth_year", y="n",
        title="Distribution of Records by Birth Year",
        labels={"birth_year": "Birth Year", "n": "Count"},
        template="plotly_white",
        color="n",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        xaxis_title="Birth Year",
        yaxis_title="Total Count",
        hovermode="x unified",
        coloraxis_showscale=False,
    )
    fig.update_traces(marker_line_color="black", marker_line_width=1, opacity=0.85)
    fig.write_image(os.path.join(OUTPUT_DIR, "births_by_year.svg"), format="svg")
    print("  -> births_by_year.svg")


def plot_lunar_histogram(df_moon: pl.DataFrame):
    df_clean = df_moon.filter(pl.col("cycle_progress").is_between(0, 1))

    fig = px.histogram(
        df_clean, x="cycle_progress", nbins=100, range_x=[0, 1],
        title="Birth Distribution Across the Lunar Cycle",
        template="plotly_white",
        color_discrete_sequence=["#3f37c9"],
    )
    fig.update_layout(
        xaxis=dict(
            tickmode="array",
            tickvals=[0, 0.25, 0.5, 0.75, 1.0],
            ticktext=["New Moon", "1st Qtr", "Full Moon", "3rd Qtr", "New Moon"],
            range=[0, 1],
        ),
        bargap=0.01,
        yaxis_title="Number of Births",
        xaxis_title="Lunar Cycle Progress",
    )
    fig.write_image(os.path.join(OUTPUT_DIR, "births_lunarcycle_distributions.svg"), format="svg")
    print("  -> births_lunarcycle_distributions.svg")


def plot_lunar_by_halfcentury(df_moon: pl.DataFrame):
    RANGES = [
        (1800, 1849, "#3f37c9"),
        (1850, 1899, "#4895ef"),
        (1900, 1949, "#4cc9f0"),
        (1950, 1999, "#7209b7"),
    ]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[f"{s}\u2013{e}" for s, e, _ in RANGES],
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )

    for idx, (start, end, color) in enumerate(RANGES):
        row, col = divmod(idx, 2)
        subset = (
            df_moon
            .filter(pl.col("birth_date").dt.year().is_between(start, end))
            .filter(pl.col("cycle_progress").is_between(0, 1))
        )
        values = subset["cycle_progress"].to_list()

        fig.add_trace(
            go.Histogram(
                x=values, nbinsx=100,
                marker_color=color, marker_line_color=color,
                marker_line_width=0.3, opacity=0.85,
                name=f"{start}\u2013{end} (n={subset.height:,})",
                showlegend=True,
            ),
            row=row + 1, col=col + 1,
        )

        for phase_x in [0.0, 0.25, 0.5, 0.75, 1.0]:
            fig.add_vline(
                x=phase_x,
                line_dash="dash",
                line_color="#F0997B" if phase_x == 0.5 else "#B4B2A9",
                line_width=1.2 if phase_x == 0.5 else 0.8,
                row=row + 1, col=col + 1,
            )

    axis_cfg = dict(
        tickmode="array",
        tickvals=[0, 0.25, 0.5, 0.75, 1.0],
        ticktext=["New", "Q1", "Full", "Q3", "New"],
        range=[0, 1],
    )
    fig.update_xaxes(**axis_cfg)
    fig.update_yaxes(title_text="Births")
    fig.update_layout(
        title="Birth distribution across the lunar cycle by half-century",
        template="plotly_white",
        height=700,
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
        bargap=0.01,
    )
    fig.write_image(os.path.join(OUTPUT_DIR, "births_lunarcycle_distributions_split.svg"), format="svg")
    print("  -> births_lunarcycle_distributions_split.svg")


def get_bins(df_moon: pl.DataFrame, start: int, end: int) -> np.ndarray:
    vals = (
        df_moon
        .filter(pl.col("birth_date").dt.year().is_between(start, end))
        .filter(pl.col("cycle_progress").is_between(0, 1))
        ["cycle_progress"].to_numpy()
    )
    counts, _ = np.histogram(vals, bins=NBINS, range=(0, 1))
    return counts.astype(float)


def fit_spectrum(counts: np.ndarray):
    detrended = counts - counts.mean()
    freqs = rfftfreq(NBINS, d=1.0 / NBINS)
    amplitudes = np.abs(rfft(detrended)) / (NBINS / 2)
    peaks, _ = find_peaks(
        amplitudes[1:],
        height=amplitudes[1:].max() * 0.1,
        distance=2,
    )
    peaks += 1
    return freqs, amplitudes, peaks


def plot_fft(df_moon: pl.DataFrame):
    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=[
            t for s, e, _ in PERIODS
            for t in (f"{s}\u2013{e}", "")
        ],
        vertical_spacing=0.08,
        horizontal_spacing=0.1,
    )

    for i, (start, end, color) in enumerate(PERIODS):
        row = i + 1
        counts = get_bins(df_moon, start, end)
        freqs, amps, peaks = fit_spectrum(counts)

        x_bins = np.linspace(0, 1, NBINS)
        detrended = counts - counts.mean()

        fig.add_trace(go.Bar(
            x=x_bins, y=detrended,
            marker_color=color, opacity=0.7,
            name=f"{start}\u2013{end}", showlegend=(i == 0),
        ), row=row, col=1)

        if len(peaks) > 0:
            top_peak = peaks[np.argmax(amps[peaks])]
            dom_freq = freqs[top_peak]
            dom_amp = amps[top_peak]
            fft_vals = rfft(detrended)
            phase = np.angle(fft_vals[top_peak])
            x_fine = np.linspace(0, 1, 500)
            fitted = dom_amp * np.cos(2 * np.pi * dom_freq * x_fine + phase)
            fig.add_trace(go.Scatter(
                x=x_fine, y=fitted,
                line=dict(color="red", width=1.5, dash="dot"),
                name=f"fit f={dom_freq:.0f}", showlegend=False,
            ), row=row, col=1)

        fig.add_trace(go.Bar(
            x=freqs[1:], y=amps[1:],
            marker_color=color, opacity=0.8,
            showlegend=False,
        ), row=row, col=2)

        for pk in peaks[:3]:
            fig.add_annotation(
                x=freqs[pk], y=amps[pk],
                text=f"f={freqs[pk]:.0f}",
                showarrow=True, arrowhead=2,
                font=dict(size=10), row=row, col=2,
                ax=0, ay=-25,
            )

    fig.update_xaxes(title_text="Cycle progress", col=1,
                     tickvals=[0, 0.25, 0.5, 0.75, 1],
                     ticktext=["New", "Q1", "Full", "Q3", "New"])
    fig.update_xaxes(title_text="Frequency (cycles/lunar month)", col=2)
    fig.update_yaxes(title_text="Births (detrended)", col=1)
    fig.update_yaxes(title_text="Amplitude", col=2)
    fig.update_layout(
        height=1100,
        title="FFT period fitting per half-century",
        template="plotly_white",
    )
    fig.write_image(os.path.join(OUTPUT_DIR, "fft.svg"), format="svg")
    print("  -> fft.svg")


def print_fft_summary(df_moon: pl.DataFrame):
    print(f"\n{'Period':<12} {'Dom. freq':>10} {'Period (days)':>15} {'Amplitude':>12}")
    print("-" * 52)
    for start, end, _ in PERIODS:
        counts = get_bins(df_moon, start, end)
        freqs, amps, peaks = fit_spectrum(counts)
        if len(peaks):
            top = peaks[np.argmax(amps[peaks])]
            f = freqs[top]
            period_days = 29.53 / f
            print(f"{start}\u2013{end}   {f:>10.1f}   {period_days:>13.1f}d   {amps[top]:>12.1f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # 1. Check for existing data
    if has_parquet_data():
        print(f"Found parquet data in {DATA_DIR}/")
    else:
        print(f"No parquet data found in {DATA_DIR}/ — running extraction...")
        run_extraction()

    # 2. Load & clean
    print("\nLoading and cleaning data...")
    df = load_and_clean()

    # 3. Compute moon phases
    print("Computing moon phases (this may take a while)...")
    df_moon = compute_moon_phases(df)

    # 4. Generate figures
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\nGenerating figures:")
    plot_births_by_year(df)
    plot_lunar_histogram(df_moon)
    plot_lunar_by_halfcentury(df_moon)
    plot_fft(df_moon)

    # 5. FFT summary table
    print_fft_summary(df_moon)

    print(f"\nDone. All figures saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
