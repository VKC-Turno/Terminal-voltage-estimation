#!/usr/bin/env python3
"""
Compute terminal voltage (Vt = OCV - I * R) for every *_with_resistance.csv file.

Usage example:
    python utils/terminal_voltage_calculation/compute_terminal_voltage.py \
        --input-dir post_processed_data/ohmic_resitance_predicted \
        --output-dir post_processed_data/terminal_voltage
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compute_terminal_voltage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a Terminal_V(V) column using Vt = OCV - Current(A) * Predicted_R_ohm.
    """
    df = df.copy()
    df["OCV"] = pd.to_numeric(df.get("OCV"), errors="coerce")
    df["Current(A)"] = pd.to_numeric(df.get("Current(A)"), errors="coerce")
    df["Predicted_R_ohm"] = pd.to_numeric(df.get("Predicted_R_ohm"), errors="coerce")
    df["Terminal_V(V)"] = df["OCV"] - df["Current(A)"] * df["Predicted_R_ohm"]
    return df


def process_file(csv_path: Path, output_dir: Path) -> Path | None:
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"[skip] {csv_path.name}: {exc}")
        return None

    required = {"OCV", "Current(A)", "Predicted_R_ohm"}
    if not required.issubset(df.columns):
        print(f"[skip] {csv_path.name}: missing columns {required - set(df.columns)}")
        return None

    df_out = compute_terminal_voltage(df)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = csv_path.name.replace("_with_resistance", "_with_terminal_voltage")
    out_path = output_dir / out_name
    df_out.to_csv(out_path, index=False)
    print(f"[ok] {csv_path.name} -> {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute terminal voltage for resistance-annotated CSVs.")
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing *_with_resistance.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to store *_with_terminal_voltage.csv outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir

    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    processed = []
    for csv_path in sorted(input_dir.glob("*_with_resistance.csv")):
        out_path = process_file(csv_path, output_dir)
        if out_path is not None:
            processed.append(out_path)

    print(f"Done. Generated {len(processed)} files in {output_dir}")


if __name__ == "__main__":
    main()
