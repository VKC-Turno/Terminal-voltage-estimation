"""Reusable helper to compute and cache Ohmic resistance-vs-SoC curves."""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------

DEFAULT_RPT_DIR = Path("/home/kcv/Desktop/terminal_voltage_calculation/post_processed_data/stitched_rpt_data/REPT_rpt")
DEFAULT_OCV_DIR = Path("/home/kcv/Desktop/terminal_voltage_calculation/data/REPT_OCV_csv"),
DEFAULT_OUT_DIR = Path("/home/kcv/Desktop/terminal_voltage_calculation/post_processed_data/ohmic_resistance_calculated")

X_COL, Y_COL = "Capacity(Ah)", "volt(V)"
STEP_COL, CYCLE_COL = "Step name", "Cycle No"
ENCODINGS = ("utf-8", "latin1")
RX_CHG = re.compile(r"^ *CCCV[_ ]*Chg *$", re.IGNORECASE)
RX_DCHG = re.compile(r"^ *CC[_ ]*DChg *$", re.IGNORECASE)
CURR_CANDS = ["Current(A)", "Current (A)", "current(A)", "Cur(A)", "I(A)", "I (A)"]
VOLT_CANDS = ["volt(V)", "Voltage(V)", "Voltage (V)", "Volt(V)"]

DEFAULT_BIN_EDGES = np.arange(0, 105, 5)

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def read_csv_any(path: Path) -> pd.DataFrame:
    last = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:
            last = exc
    raise last if last else FileNotFoundError(path)


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def pick_first_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def prep_numeric(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def split_steps(df: pd.DataFrame):
    if STEP_COL not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    s = df[STEP_COL].astype(str).str.strip()
    return df[s.str.match(RX_CHG, na=False)].copy(), df[s.str.match(RX_DCHG, na=False)].copy()


def compute_soc_vi(df_step: pd.DataFrame, mode: str, x_col=X_COL, v_col=Y_COL):
    """Return (SoC %, voltage, current, Qmax)."""
    if df_step.empty:
        return np.array([]), np.array([]), np.array([]), np.nan
    q = df_step[x_col].to_numpy(float)
    v = df_step[v_col].to_numpy(float)
    i_col = pick_first_col(df_step, CURR_CANDS)
    i = df_step[i_col].to_numpy(float) if i_col else np.zeros_like(v)
    qmax = np.nanmax(np.abs(q))
    if not np.isfinite(qmax) or qmax <= 0:
        return np.array([]), np.array([]), np.array([]), np.nan
    soc = 100 * q / qmax if mode == "chg" else 100 * (qmax - np.abs(q)) / qmax
    return soc, v, i, qmax


def collect_ocv(base: str, ocv_dir: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(ocv_dir.glob(f"{base}*.csv")):
        try:
            frames.append(normalize_cols(read_csv_any(f)))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def has_ocv(base: str, ocv_dir: Path) -> bool:
    return any(ocv_dir.glob(f"{base}*.csv"))


def resistance_bins_from_cycles(rpt_soc_list, rpt_v_list, rpt_i_list,
                                soc_ocv, v_ocv, i_ocv, bin_centers):
    """Compute mean resistance (mV/A) and mean voltage at bin centers."""
    if not rpt_soc_list or soc_ocv.size == 0:
        return None, None
    order = np.argsort(soc_ocv)
    soc_ref, v_ref, i_ref = soc_ocv[order], v_ocv[order], i_ocv[order]
    R_all, V_all = [], []
    for s, v, i in zip(rpt_soc_list, rpt_v_list, rpt_i_list):
        idx = np.argsort(s)
        s, v, i = s[idx], v[idx], i[idx]
        v_cell = np.interp(bin_centers, s, v, left=np.nan, right=np.nan)
        i_cell = np.interp(bin_centers, s, i, left=np.nan, right=np.nan)
        v_ref_interp = np.interp(bin_centers, soc_ref, v_ref, left=np.nan, right=np.nan)
        i_ref_interp = np.interp(bin_centers, soc_ref, i_ref, left=0.0, right=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_curve = (v_cell - v_ref_interp) / (i_cell - i_ref_interp)
        R_all.append(r_curve)
        V_all.append(v_cell)
    R_arr = np.vstack(R_all)
    V_arr = np.vstack(V_all)
    return np.nanmean(R_arr, axis=0) * 1000.0, np.nanmean(V_arr, axis=0)


@dataclass
class OhmicResistanceCalculator:
    """
    Compute Ohmic resistance curves (mV/A) versus SoC for cells using paired
    RPT detail logs and OCV mid-curve CSVs.
    """

    rpt_dir: Path = DEFAULT_RPT_DIR
    ocv_dir: Path = DEFAULT_OCV_DIR
    output_dir: Path = DEFAULT_OUT_DIR
    bin_edges: Iterable[float] = field(default_factory=lambda: DEFAULT_BIN_EDGES.copy())

    def __post_init__(self) -> None:
        self.rpt_dir = Path(self.rpt_dir)
        self.ocv_dir = Path(self.ocv_dir)
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bin_edges = np.asarray(self.bin_edges, dtype=float)
        if self.bin_edges.ndim != 1 or self.bin_edges.size < 2:
            raise ValueError("bin_edges must be a 1-D array with at least 2 values.")
        self.bin_centers = 0.5 * (self.bin_edges[:-1] + self.bin_edges[1:])

    # ------------------------------------------------------------------ #
    # Core processing
    # ------------------------------------------------------------------ #

    def process_cell_file(self, rpt_file: Path, save_curve: bool = True) -> Optional[dict]:
        """
        Build resistance curves for a single RPT CSV.

        Returns a dict containing computed arrays, or None when inputs are missing.
        """
        rpt_file = Path(rpt_file)
        base = rpt_file.stem

        if not has_ocv(base, self.ocv_dir):
            return None

        ocv = collect_ocv(base, self.ocv_dir)
        if ocv.empty:
            return None
        ocv = normalize_cols(ocv)
        vcol_ocv = pick_first_col(ocv, VOLT_CANDS) or Y_COL
        ocv = prep_numeric(ocv, [X_COL, vcol_ocv, CYCLE_COL] + CURR_CANDS)
        ocv_chg, ocv_dch = split_steps(ocv)
        soc_ocv_c, v_ocv_c, i_ocv_c, _ = compute_soc_vi(ocv_chg, "chg", X_COL, vcol_ocv)
        soc_ocv_d, v_ocv_d, i_ocv_d, _ = compute_soc_vi(ocv_dch, "dchg", X_COL, vcol_ocv)

        rpt = normalize_cols(read_csv_any(rpt_file))
        vcol_rpt = pick_first_col(rpt, VOLT_CANDS) or Y_COL
        rpt = prep_numeric(rpt, [X_COL, vcol_rpt, CYCLE_COL] + CURR_CANDS)
        rpt_chg, rpt_dch = split_steps(rpt)

        def collect_cycles(rpt_df: pd.DataFrame, mode: str):
            socs, volts, currents = [], [], []
            if not rpt_df.empty and CYCLE_COL in rpt_df.columns:
                for cyc in np.sort(rpt_df[CYCLE_COL].dropna().unique()):
                    d = rpt_df[rpt_df[CYCLE_COL] == cyc]
                    s, v, i, _ = compute_soc_vi(d, mode, X_COL, vcol_rpt)
                    if s.size:
                        socs.append(s)
                        volts.append(v)
                        currents.append(i)
            return socs, volts, currents

        socs_chg, volts_chg, currs_chg = collect_cycles(rpt_chg, "chg")
        socs_dch, volts_dch, currs_dch = collect_cycles(rpt_dch, "dchg")

        Rc, Vc = resistance_bins_from_cycles(
            socs_chg, volts_chg, currs_chg,
            soc_ocv_c, v_ocv_c, i_ocv_c, self.bin_centers
        ) if soc_ocv_c.size else (None, None)
        Rd, Vd = resistance_bins_from_cycles(
            socs_dch, volts_dch, currs_dch,
            soc_ocv_d, v_ocv_d, i_ocv_d, self.bin_centers
        ) if soc_ocv_d.size else (None, None)

        if Rc is None and Rd is None:
            return None

        df_out = pd.DataFrame({"SoC(%)": self.bin_centers})
        if Rc is not None:
            df_out["Charge_R_mean(mΩ)"] = Rc
            if Vc is not None:
                df_out["Charge_V_mean(V)"] = Vc
        if Rd is not None:
            df_out["Discharge_R_mean(mΩ)"] = Rd
            if Vd is not None:
                df_out["Discharge_V_mean(V)"] = Vd

        csv_path = self.output_dir / f"{base}_resistance_vs_soc.csv"
        if save_curve:
            df_out.to_csv(csv_path, index=False)

        return {
            "cell": base,
            "Rc": Rc,
            "Vc": Vc,
            "Rd": Rd,
            "Vd": Vd,
            "csv_path": csv_path if save_curve else None,
        }

    def process_directory(
        self,
        pattern: str = "*.csv",
        *,
        save_pickle: bool = True,
        save_cycle_capacity: bool = True,
    ) -> list[dict]:
        """
        Run the resistance extraction for every RPT CSV matching pattern.

        Returns a list of per-cell result dictionaries.
        """
        results: list[dict] = []
        for rpt_file in sorted(self.rpt_dir.glob(pattern)):
            res = self.process_cell_file(rpt_file)
            if res:
                results.append(res)

        if save_pickle and results:
            self._save_results(results)

        if save_cycle_capacity:
            self.save_cycle_capacity_summary(pattern=pattern)

        return results

    # ------------------------------------------------------------------ #
    # Outputs
    # ------------------------------------------------------------------ #

    def _save_results(self, results: list[dict]) -> None:
        pickle_path = self.output_dir / "ohmic_resistance_results.pkl"
        with open(pickle_path, "wb") as fh:
            pickle.dump(results, fh)
        np.savetxt(self.output_dir / "bin_centers.csv", self.bin_centers, delimiter=",")
        print(f"[ohmic] Saved {len(results)} cell curves → {self.output_dir}")

    def save_cycle_capacity_summary(self, pattern: str = "*.csv") -> Path:
        """
        Aggregate max charge/discharge capacity per cycle across all cells.
        """
        records = []
        for rpt_file in sorted(self.rpt_dir.glob(pattern)):
            try:
                df = read_csv_any(rpt_file)
            except Exception:
                continue
            df = prep_numeric(df, [CYCLE_COL, "Capacity(Ah)"])
            for mode, rx in (("charge", RX_CHG), ("discharge", RX_DCHG)):
                if STEP_COL not in df.columns:
                    continue
                mask = df[STEP_COL].astype(str).str.match(rx, na=False)
                grouped = df[mask].groupby(CYCLE_COL)["Capacity(Ah)"].apply(lambda s: s.abs().max())
                for cyc, qmax in grouped.items():
                    records.append({
                        "cell": rpt_file.stem,
                        "mode": mode,
                        "cycle": cyc,
                        "Qmax_Ah": qmax,
                    })
        out_path = self.output_dir / "cycle_capacity_df.csv"
        if records:
            pd.DataFrame(records).to_csv(out_path, index=False)
        else:
            pd.DataFrame(columns=["cell", "mode", "cycle", "Qmax_Ah"]).to_csv(out_path, index=False)
        return out_path


def main():
    calculator = OhmicResistanceCalculator()
    calculator.process_directory()


if __name__ == "__main__":
    main()
