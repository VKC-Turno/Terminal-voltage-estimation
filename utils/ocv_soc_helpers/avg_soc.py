import numpy as np
import pandas as pd
import re
from pathlib import Path
from typing import Dict, Tuple

def build_ocv_cache(
    data_dir: str = "/home/kcv/Desktop/REPT_RPT_OCV_analysis/REPT_OCV_csv",
    cache_dir: str = "/home/kcv/Desktop/REPT_RPT_OCV_analysis/OCV_analysis",
    bin_size: float = 5.0,
    min_pts_per_bin: int = 5,
    encoding: str = "latin1",
    x_col: str = "Capacity(Ah)",
    y_col: str = "volt(V)",
    step_col: str = "Step name",
    chg_name: str = "CCCV_Chg",
    dchg_name: str = "CC_DChg",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[float, float]]]:
    """
    Build 'mid-curve' (avg of charge/discharge) OCV cache for all CSVs in data_dir.

    Returns:
        mid_curves: {cell_id -> 2xN array [SoC(%), Voltage(V)]}
        meta: {cell_id -> (Qchg_max_Ah, Qdchg_max_Ah)}

    Saves:
        {cache_dir}/soc_voltage_cache_bins{bin_size:g}.npz
        {cache_dir}/soc_meta_bins{bin_size:g}.npz
    """
    DATA_DIR = Path(data_dir)
    CACHE_DIR = Path(cache_dir)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def extract_cell_number(stem: str) -> str:
        m = re.search(r'_(\d{3,5})(?=\(Detailed)', stem)
        num = m.group(1) if m else re.findall(r'(\d+)', stem)[-1]
        return str(int(num))  # strip leading zeros

    def soc_from_step(df_step: pd.DataFrame, mode: str):
        if df_step.empty:
            return np.array([]), np.array([]), np.nan
        q = df_step[x_col].to_numpy(float)
        v = df_step[y_col].to_numpy(float)
        qmax = np.nanmax(np.abs(q))
        if not np.isfinite(qmax) or qmax <= 0:
            return np.array([]), np.array([]), np.nan
        soc = 100 * q / qmax if mode == "chg" else 100 * (qmax - np.abs(q)) / qmax
        return soc, v, qmax

    def bin_mean(soc: np.ndarray, v: np.ndarray, edges: np.ndarray) -> np.ndarray:
        if soc.size == 0:
            return np.full(len(edges) - 1, np.nan)
        idx = np.digitize(soc, edges) - 1
        out = np.full(len(edges) - 1, np.nan)
        for b in range(len(out)):
            m = idx == b
            if np.count_nonzero(m) >= min_pts_per_bin:
                out[b] = np.nanmean(v[m])
        return out

    # SoC bins
    edges = np.arange(0, 100 + bin_size + 1e-12, bin_size)
    centers = 0.5 * (edges[:-1] + edges[1:])

    mid_curves, meta = {}, {}
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        print(f"⚠️ No CSV files found in {DATA_DIR}")

    for file in files:
        try:
            df = pd.read_csv(file, encoding=encoding)
        except Exception as e:
            print(f"Read error {file.name}: {e}")
            continue
        df.columns = df.columns.str.strip()
        if not all(c in df.columns for c in [x_col, y_col, step_col]):
            print(f"Skipping {file.name}: required columns missing.")
            continue

        cell_id = extract_cell_number(file.stem)
        df_chg = df[df[step_col] == chg_name]
        df_dchg = df[df[step_col] == dchg_name]

        soc_c, v_c, qchg = soc_from_step(df_chg, "chg")
        soc_d, v_d, qdch = soc_from_step(df_dchg, "dchg")

        vc_bin = bin_mean(soc_c, v_c, edges)
        vd_bin = bin_mean(soc_d, v_d, edges)

        both = np.isfinite(vc_bin) & np.isfinite(vd_bin)
        if not np.any(both):
            print(f"{file.stem}: no overlapping bins; skipped.")
            continue

        v_mid = 0.5 * (vc_bin[both] + vd_bin[both])
        s_mid = centers[both]

        mid_curves[cell_id] = np.vstack((s_mid, v_mid))
        meta[cell_id] = (float(qchg), float(qdch))

    # Save with bin size in the filenames
    cache_path = CACHE_DIR / f"soc_voltage_cache_bins{bin_size:g}.npz"
    meta_path  = CACHE_DIR / f"soc_meta_bins{bin_size:g}.npz"
    np.savez_compressed(cache_path, **mid_curves)
    np.savez(meta_path, **{k: np.array(v) for k, v in meta.items()})

    print(f"✅ Cached {len(mid_curves)} cells → {cache_path.name}, {meta_path.name}")
    return mid_curves, meta
