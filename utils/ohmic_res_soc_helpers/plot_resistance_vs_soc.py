#!/usr/bin/env python3
"""
Plot predicted resistance vs SoC for a specific cycle across all cells.

Two figures are produced:
  • Charge steps (lines colored by cell)
  • Discharge steps

Example:
    python plot_resistance_vs_soc.py \
        --with-resistance-dir post_processed_data/ohmic_resitance_predicted \
        --cycle 1 \
        --output-dir results/ohmic_resistance/cycle_1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import pandas as pd
import plotly.express as px


STEP_NAMES = {
    "charge": ("Chg",),
    "discharge": ("DChg",),
}


def collect_step_data(
    data_dir: Path,
    cycle: int,
    step: Literal["charge", "discharge"],
) -> pd.DataFrame:
    """
    Aggregate rows for the requested cycle/step across every cell CSV.
    """
    records = []
    keywords = STEP_NAMES[step]
    usecols = ["Cycle No", "Step name", "SOC", "Predicted_R_ohm"]
    for csv_path in sorted(data_dir.glob("*_with_resistance.csv")):
        try:
            df = pd.read_csv(csv_path, usecols=usecols)
        except Exception as exc:
            print(f"[skip] {csv_path.name}: {exc}")
            continue

        df = df[df["Cycle No"] == cycle]
        if df.empty:
            continue
        mask = df["Step name"].astype(str).str.contains("|".join(keywords), case=False, na=False)
        df = df[mask]
        if df.empty:
            continue
        df["SOC"] = pd.to_numeric(df["SOC"], errors="coerce")
        df["Predicted_R_ohm"] = pd.to_numeric(df["Predicted_R_ohm"], errors="coerce")
        df = df.sort_values("SOC")
        df["cell"] = csv_path.stem.replace("_with_resistance", "")
        df = df.dropna(subset=["SOC", "Predicted_R_ohm"])
        if df.empty:
            continue
        records.append(df[["cell", "SOC", "Predicted_R_ohm"]])
    if not records:
        raise ValueError(
            f"No data found for cycle {cycle} and step '{step}' in {data_dir}"
        )
    return pd.concat(records, ignore_index=True)


def plot_curves(
    df: pd.DataFrame,
    step: Literal["charge", "discharge"],
    renderer: str = "notebook",
    save_path: Path | None = None,
):
    title = f"Predicted resistance vs SoC — {step.capitalize()} (cycle view)"
    fig = px.line(
        df,
        x="SOC",
        y="Predicted_R_ohm",
        color="cell",
        title=title,
        labels={"SOC": "State of Charge (%)", "Predicted_R_ohm": "Predicted Resistance (Ω)", "cell": "Cell"},
    )
    fig.update_traces(mode="lines+markers", marker=dict(size=4, opacity=0.6))
    fig.update_layout(template="plotly_white")
    if renderer:
        fig.show(renderer=renderer)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(save_path, scale=2)
        print(f"[saved] {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot predicted resistance vs SoC per cycle for all cells.")
    parser.add_argument(
        "--with-resistance-dir",
        type=Path,
        required=True,
        help="Directory containing *_with_resistance.csv files.",
    )
    parser.add_argument(
        "--cycle",
        type=int,
        required=True,
        help="Cycle number to visualize.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional directory to store PNG files.",
    )
    parser.add_argument(
        "--renderer",
        default="notebook",
        help="Plotly renderer (set to '' to disable interactive display).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.with_resistance_dir
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    for step in ("charge", "discharge"):
        df = collect_step_data(data_dir, args.cycle, step)
        save_path = None
        if args.output_dir:
            suffix = f"cycle_{args.cycle}_{step}.png"
            save_path = args.output_dir / suffix
        plot_curves(df, step, renderer=args.renderer, save_path=save_path)


if __name__ == "__main__":
    main()
