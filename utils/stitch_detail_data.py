import argparse
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_ENGINE = "openpyxl"
DEFAULT_SHEET_PATTERN = r"^\s*detail(?:ed)?\s*[_\s-]*data\s*\d*\s*$"
# Strip trailing "(n)" from the stem to get the base *cell* name
STRIP_SEQ_RX = re.compile(r"\(\d+\)$")

def base_cell_name(xlsx_path: Path) -> str:
    """
    From 'C_LFP_REPT_1_150_0004(2).xlsx' -> 'C_LFP_REPT_1_150_0004'
    """
    stem = xlsx_path.stem
    return STRIP_SEQ_RX.sub("", stem)

def append_df_to_csv(df: pd.DataFrame, out_csv: Path):
    header = not out_csv.exists()
    df.to_csv(out_csv, mode="a", header=header, index=False)

def stitch_detail_sheets(
    input_dir: Path,
    output_dir: Path,
    *,
    engine: str = DEFAULT_ENGINE,
    usecols: Iterable[str] | None = None,
    sheet_pattern: str = DEFAULT_SHEET_PATTERN,
) -> None:
    """
    Gather matching "detail data" sheets from every workbook in input_dir and
    append them into per-cell CSVs inside output_dir.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sheet_rx = re.compile(sheet_pattern, re.IGNORECASE)

    files = sorted(input_dir.glob("*.xlsx"))
    if not files:
        print(f"No .xlsx files found in {input_dir.resolve()}")
        return

    for xlsx in files:
        try:
            xl = pd.ExcelFile(xlsx, engine=engine)
        except Exception as e:
            print(f"[skip] {xlsx.name}: cannot open ({e})")
            continue

        # find matching sheets
        sheets = [s for s in xl.sheet_names if sheet_rx.match(str(s))]
        if not sheets:
            continue

        cell_name = base_cell_name(xlsx)
        out_csv = output_dir / f"{cell_name}.csv"

        for s in sheets:
            try:
                df = pd.read_excel(xlsx, sheet_name=s, engine=engine, usecols=usecols)
            except Exception as e:
                print(f"[warn] {xlsx.name}::{s}: {e}")
                continue

            # light cleanup + optional provenance
            df.columns = [str(c).strip() for c in df.columns]
            df.insert(0, "source_file", xlsx.name)
            df.insert(1, "sheet_name", str(s))

            append_df_to_csv(df, out_csv)

        print(f"[ok] appended {xlsx.name} → {out_csv.name}")

    print(f"\nDone. Per-cell CSVs saved in: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stitch 'detail data' Excel sheets into per-cell CSVs.")
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing the RPT Excel files (*.xlsx).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Destination directory for per-cell CSVs.",
    )
    parser.add_argument(
        "--engine",
        default=DEFAULT_ENGINE,
        help=f"Pandas Excel engine to use (default: {DEFAULT_ENGINE}).",
    )
    parser.add_argument(
        "--sheet-pattern",
        default=DEFAULT_SHEET_PATTERN,
        help="Regex (case-insensitive) to select detail-data sheets.",
    )
    parser.add_argument(
        "--usecols",
        nargs="+",
        help="Optional column subset passed to pandas.read_excel.",
    )
    return parser.parse_args()


