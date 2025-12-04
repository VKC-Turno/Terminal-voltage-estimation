from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image


def max_capacities(df: pd.DataFrame) -> tuple[float, float]:
    chg_mask = df["Step name"].str.contains("Chg", case=False, na=False)
    dch_mask = df["Step name"].str.contains("DChg", case=False, na=False)
    qchg = pd.to_numeric(df.loc[chg_mask, "Capacity(Ah)"], errors="coerce").abs().max()
    qdchg = pd.to_numeric(df.loc[dch_mask, "Capacity(Ah)"], errors="coerce").abs().max()
    return float(qchg), float(qdchg)


@dataclass
class SocOcvGenerator:
    """
    Helper that converts RPT detail logs into SOC + OCV datasets per cell.

    Parameters
    ----------
    cluster_obj : object
        Calibrated ClusterCells-like model that exposes:
          - predict_cluster_from_capacity(Qchg, Qdchg)
          - voltage_from_soc(cluster_id, soc_values)
          - soc_from_voltage(cluster_id, voltage)
    default_soc : float
        Fallback SOC (%) when a prior resting voltage is unavailable.
    """

    cluster_obj: object
    default_soc: float = 50.0

    def calculate_soc_from_rpt(self, path: Path) -> pd.DataFrame:
        """Load a per-cell CSV and compute SOC vs time."""
        df = pd.read_csv(path).copy()
        df = df.sort_values("Absolute time").reset_index(drop=True)

        df["Current(A)"] = pd.to_numeric(df["Current(A)"], errors="coerce")
        df["Capacity(Ah)"] = pd.to_numeric(df["Capacity(Ah)"], errors="coerce")
        df["volt(V)"] = pd.to_numeric(df["volt(V)"], errors="coerce")
        df["Absolute time"] = pd.to_datetime(df["Absolute time"])
        df["time_s"] = (df["Absolute time"] - df["Absolute time"].iloc[0]).dt.total_seconds()

        qchg, qdchg = max_capacities(df)

        rest_mask = df["Step name"].str.contains("Rest", case=False, na=False)
        if rest_mask.any() and self.cluster_obj is not None:
            cluster_id = int(self.cluster_obj.predict_cluster_from_capacity(Qchg=qchg, Qdchg=qdchg))
            last_rest_voltage = float(df.loc[rest_mask, "volt(V)"].iloc[-1])
            prev_soc = self.cluster_obj.soc_from_voltage(cluster_id, last_rest_voltage)
        else:
            prev_soc = self.default_soc

        soc_values = np.zeros(len(df))
        for _, cycle_df in df.groupby("Cycle No", sort=True):
            idx = cycle_df.index
            current = cycle_df["Current(A)"].to_numpy(float)
            time_s = cycle_df["time_s"].to_numpy(float)
            dt = np.diff(time_s, prepend=time_s[0])

            step_mode = "charge" if np.nanmean(current) >= 0 else "discharge"
            max_cap = qchg if step_mode == "charge" else qdchg
            if not np.isfinite(max_cap) or max_cap <= 0:
                max_cap = qchg if qchg > 0 else qdchg

            delta_soc = 100.0 * (current * dt) / (3600.0 * max_cap)
            soc_segment = prev_soc + np.cumsum(delta_soc)
            soc_values[idx] = soc_segment
            prev_soc = float(soc_segment[-1])

        df["SOC"] = soc_values
        return df

    def calculate_ocv_from_soc(self, soc_df: pd.DataFrame) -> pd.DataFrame:
        """Attach OCV estimates derived from the learned mid-curves."""
        if self.cluster_obj is None:
            raise ValueError("cluster_obj is required to compute OCV from SOC.")

        qchg, qdchg = max_capacities(soc_df)
        cluster_id = int(self.cluster_obj.predict_cluster_from_capacity(Qchg=qchg, Qdchg=qdchg))
        soc_df = soc_df.copy()
        soc_df["OCV"] = self.cluster_obj.voltage_from_soc(cluster_id, soc_df["SOC"].to_numpy(float))
        return soc_df

    def _create_soc_ocv_figures(
        self,
        soc_ocv_df: pd.DataFrame,
        *,
        cell_id: str,
        renderer: Optional[str] = "notebook",
    ) -> list:
        figures = []

        fig_soc = px.scatter(
            soc_ocv_df,
            x="time_s",
            y="SOC",
            color="Step name",
            title=f"SOC vs Time — {cell_id}",
            labels={"time_s": "Time (s)", "SOC": "State of Charge (%)", "Step name": "Step"},
        )
        fig_soc.update_traces(marker=dict(size=4), mode="markers")
        if renderer:
            fig_soc.show(renderer=renderer)
        figures.append(fig_soc)

        fig_ocv = px.scatter(
            soc_ocv_df,
            x="time_s",
            y="OCV",
            color="Step name",
            title=f"OCV vs Time — {cell_id}",
            labels={"time_s": "Time (s)", "OCV": "Voltage (V)", "Step name": "Step"},
        )
        fig_ocv.update_traces(mode="markers", marker=dict(size=4))
        if renderer:
            fig_ocv.show(renderer=renderer)
        figures.append(fig_ocv)

        return figures

    def _resolve_pdf_path(self, destination: Path | str, cell_id: str) -> Path:
        pdf_path = Path(destination)
        if pdf_path.suffix.lower() != ".pdf":
            pdf_path.mkdir(parents=True, exist_ok=True)
            pdf_path = pdf_path / f"{cell_id}_plots.pdf"
        else:
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
        return pdf_path

    def _save_figures_to_pdf(self, figures: list, pdf_path: Path) -> None:
        if not figures:
            return
        images = []
        for fig in figures:
            try:
                png_bytes = fig.to_image(format="png", scale=2)
            except Exception as exc:
                print(f"[warn] Unable to render figure to image for {pdf_path.name}: {exc}")
                return
            image = Image.open(BytesIO(png_bytes)).convert("RGB")
            images.append(image)

        first, *rest = images
        first.save(pdf_path, format="PDF", save_all=True, append_images=rest)
        print(f"[plots] Saved plots to {pdf_path}")

    def process_cell_file(
        self,
        input_path: Path,
        output_dir: Optional[Path] = None,
        *,
        save: bool = True,
        output_name: Optional[str] = None,
        plots_pdf_path: Optional[Path | str] = None,
        show_plots: bool = True,
        plot_renderer: str = "notebook",
    ) -> pd.DataFrame:
        """
        Build the SOC + OCV dataframe for a single cell and optionally persist it.

        Returns the SOC/OCV dataframe (even if saved to disk).
        """
        input_path = Path(input_path)
        soc_df = self.calculate_soc_from_rpt(input_path)
        soc_ocv_rpt_df = self.calculate_ocv_from_soc(soc_df)
        cell_id = input_path.stem

        if save:
            if output_dir is None:
                raise ValueError("output_dir must be provided when save=True.")
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            fname = output_name or input_path.name
            out_path = output_dir / fname
            soc_ocv_rpt_df.to_csv(out_path, index=False)
            print(f"[saved] {input_path.name} -> {out_path}")

        figures: list = []
        if show_plots or plots_pdf_path:
            renderer = plot_renderer if show_plots else None
            figures = self._create_soc_ocv_figures(soc_ocv_rpt_df, cell_id=cell_id, renderer=renderer)

        if plots_pdf_path:
            pdf_path = self._resolve_pdf_path(plots_pdf_path, cell_id)
            self._save_figures_to_pdf(figures, pdf_path)

        return soc_ocv_rpt_df

    def process_directory(
        self,
        input_dir: Path,
        output_dir: Path,
        pattern: str = "*.csv",
        plots_pdf_dir: Optional[Path] = None,
        show_plots: bool = False,
        plot_renderer: str = "notebook",
    ) -> dict[str, Path]:
        """
        Process every file matching pattern inside input_dir and save results
        to output_dir. Returns a mapping of cell filename -> saved path.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if plots_pdf_dir:
            plots_pdf_dir = Path(plots_pdf_dir)
            plots_pdf_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: dict[str, Path] = {}
        for csv_path in sorted(input_dir.glob(pattern)):
            pdf_path = None
            if plots_pdf_dir:
                pdf_path = plots_pdf_dir / f"{csv_path.stem}_plots.pdf"
            self.process_cell_file(
                csv_path,
                output_dir=output_dir,
                save=True,
                plots_pdf_path=pdf_path,
                show_plots=show_plots,
                plot_renderer=plot_renderer,
            )
            saved_paths[csv_path.name] = output_dir / csv_path.name
        return saved_paths


# ---------------------------------------------------------------------------
# Backwards-compatible functional wrappers (optional use in notebooks)
# ---------------------------------------------------------------------------

def calculate_ocv_from_soc_data(soc_df: pd.DataFrame, cluster_obj) -> pd.DataFrame:
    generator = SocOcvGenerator(cluster_obj=cluster_obj)
    return generator.calculate_ocv_from_soc(soc_df)


def calculate_soc_from_rpt(cluster_obj, path: Path, default_soc: float = 50.0) -> pd.DataFrame:
    generator = SocOcvGenerator(cluster_obj=cluster_obj, default_soc=default_soc)
    return generator.calculate_soc_from_rpt(path)
