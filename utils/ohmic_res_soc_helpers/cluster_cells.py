"""
Tools to cluster cells in Qmax space and predict the cluster for new cells.

Usage example (inside a notebook or script):

    from utils.ohmic_res_soc_helpers.cluster_cells import ResistanceClusterer
    clusterer = ResistanceClusterer(
        ohmic_output_dir=Path("post_processed_data/ohmic_resistance_calculated"),
        n_clusters=3,
    )
    clusterer.fit()
    new_cluster = clusterer.predict_cluster(qchg_ah=151.2, qdchg_ah=149.8)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


@dataclass
class ResistanceClusterer:
    """
    Clusters cells based on absolute charge/discharge Qmax values
    and predicts the closest cluster for new cells.
    """

    ohmic_output_dir: Path
    n_clusters: int = 3
    random_state: int = 0
    cycle_capacity_filename: str = "cycle_capacity_df.csv"

    def __post_init__(self) -> None:
        self.ohmic_output_dir = Path(self.ohmic_output_dir)
        self.cycle_capacity_path = self.ohmic_output_dir / self.cycle_capacity_filename
        self._scaler: Optional[StandardScaler] = None
        self._kmeans: Optional[KMeans] = None
        self.qmax_table: Optional[pd.DataFrame] = None
        self.res_cluster_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ #
    # Data loading
    # ------------------------------------------------------------------ #
    def load_qmax_table(self) -> pd.DataFrame:
        """
        Build a pivot table with per-cell max charge/discharge capacities (Ah).
        """
        if not self.cycle_capacity_path.exists():
            raise FileNotFoundError(
                f"Cycle capacity file not found: {self.cycle_capacity_path}"
            )
        cycle_caps = pd.read_csv(self.cycle_capacity_path)
        qmax_wide = (
            cycle_caps.pivot_table(
                index="cell", columns="mode", values="Qmax_Ah", aggfunc="max"
            )
            .rename(columns={"charge": "Qmax_charge_Ah", "discharge": "Qmax_discharge_Ah"})
            .fillna(0.0)
        )
        self.qmax_table = qmax_wide
        return qmax_wide

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(self) -> pd.DataFrame:
        """
        Fit StandardScaler + KMeans on existing cells.
        Returns the Qmax table annotated with cluster labels.
        """
        if self.qmax_table is None:
            self.load_qmax_table()

        X = self.qmax_table[["Qmax_charge_Ah", "Qmax_discharge_Ah"]].to_numpy()
        self._scaler = StandardScaler().fit(X)
        X_scaled = self._scaler.transform(X)
        self._kmeans = KMeans(
            n_clusters=self.n_clusters, random_state=self.random_state, n_init=20
        ).fit(X_scaled)

        self.qmax_table["cluster"] = self._kmeans.labels_
        return self.qmax_table

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict_cluster(
        self,
        qchg_ah: float | None = None,
        qdchg_ah: float | None = None,
        *,
        cell_row: Optional[pd.Series] = None,
        cell_id: Optional[str] = None,
    ) -> int:
        """
        Predict which cluster a cell belongs to based on its charge/discharge Qmax.
        Provide either (qchg_ah & qdchg_ah) or a row/cell_id from the fitted table.
        """
        if self._scaler is None or self._kmeans is None:
            raise RuntimeError("Call fit() before predicting clusters.")

        if cell_row is not None:
            qchg_ah = float(cell_row["Qmax_charge_Ah"])
            qdchg_ah = float(cell_row["Qmax_discharge_Ah"])
        elif cell_id is not None:
            if self.qmax_table is None or "Qmax_charge_Ah" not in self.qmax_table.columns:
                self.fit()
            row = self.qmax_table.loc[cell_id]
            qchg_ah = float(row["Qmax_charge_Ah"])
            qdchg_ah = float(row["Qmax_discharge_Ah"])

        if qchg_ah is None or qdchg_ah is None:
            raise ValueError("Provide qchg_ah & qdchg_ah, or cell_row, or cell_id.")

        features = np.array([[qchg_ah, qdchg_ah]], dtype=float)
        features_scaled = self._scaler.transform(features)
        return int(self._kmeans.predict(features_scaled)[0])

    def assign_clusters_to_existing_cells(self) -> pd.Series:
        """
        Convenience helper: returns the cluster label for each known cell.
        """
        if self.qmax_table is None or "cluster" not in self.qmax_table.columns:
            self.fit()
        return self.qmax_table["cluster"].copy()

    def cluster_qmax_summary(self) -> pd.DataFrame:
        """
        Return the maximum Qmax charge/discharge per cluster.
        """
        if self.qmax_table is None or "cluster" not in self.qmax_table.columns:
            self.fit()
        summary = (
            self.qmax_table.groupby("cluster")[["Qmax_charge_Ah", "Qmax_discharge_Ah"]]
            .max()
            .sort_index()
        )
        return summary

    def plot_capacity_space(
        self,
        *,
        save_dir: Path | str | None = None,
        renderer: str = "notebook",
    ) -> Optional[Path]:
        """
        Plot |Qchg|max vs |Qdchg|max colored by cluster and optionally save a PNG.
        """
        if self.qmax_table is None or "cluster" not in self.qmax_table.columns:
            self.fit()

        qmax_plot = self.qmax_table.reset_index().rename(columns={"index": "cell"})
        qmax_plot["cell_num"] = qmax_plot["cell"].str.extract(r"(\d+)$").astype(int)

        fig = px.scatter(
            qmax_plot,
            x="Qmax_charge_Ah",
            y="Qmax_discharge_Ah",
            color="cluster",
            text="cell_num",
            hover_data=["cell", "Qmax_charge_Ah", "Qmax_discharge_Ah"],
            title="Capacity space: |Qchg|max vs |Qdchg|max by cluster",
            labels={
                "Qmax_charge_Ah": "Abs Qmax Charge (Ah)",
                "Qmax_discharge_Ah": "Abs Qmax Discharge (Ah)",
                "cluster": "Cluster",
            },
        )
        fig.update_traces(
            marker=dict(size=10, line=dict(width=1, color="white")),
            textposition="top center",
        )
        fig.update_layout(template="plotly_white")

        if renderer:
            fig.show(renderer=renderer)

        png_path: Optional[Path] = None
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            png_path = save_dir / "resistance_vs_soc_calculated_clusters.png"
            fig.write_image(png_path, scale=2)
        return png_path

    # ------------------------------------------------------------------ #
    # Resistance-vs-SoC clustering visuals
    # ------------------------------------------------------------------ #
    def load_resistance_cluster_df(self) -> pd.DataFrame:
        """
        Load resistance-vs-SoC curves and attach cluster + Qmax metadata.
        """
        if self.qmax_table is None or "cluster" not in self.qmax_table.columns:
            self.fit()

        records = []
        resistance_files = sorted(self.ohmic_output_dir.glob("*_resistance_vs_soc.csv"))
        for csv_path in resistance_files:
            cell_id = csv_path.stem.replace("_resistance_vs_soc", "")
            if cell_id not in self.qmax_table.index:
                continue
            df = pd.read_csv(csv_path)
            if {"Charge_R_mean(Ohm)", "Discharge_R_mean(Ohm)"}.issubset(df.columns):
                cols = ["SoC(%)", "Charge_R_mean(Ohm)", "Discharge_R_mean(Ohm)"]
                df = df[cols]
            elif {"Charge_R_mean(mΩ)", "Discharge_R_mean(mΩ)"}.issubset(df.columns):
                cols = ["SoC(%)", "Charge_R_mean(mΩ)", "Discharge_R_mean(mΩ)"]
                df = df[cols].copy()
                df["Charge_R_mean(Ohm)"] = df["Charge_R_mean(mΩ)"] / 1000.0
                df["Discharge_R_mean(Ohm)"] = df["Discharge_R_mean(mΩ)"] / 1000.0
                df.drop(columns=["Charge_R_mean(mΩ)", "Discharge_R_mean(mΩ)"], inplace=True)
            else:
                continue
            df["cell"] = cell_id
            df["cluster"] = self.qmax_table.loc[cell_id, "cluster"]
            melted = df.melt(
                id_vars=["cell", "cluster", "SoC(%)"],
                value_vars=["Charge_R_mean(Ohm)", "Discharge_R_mean(Ohm)"],
                var_name="Step",
                value_name="Resistance (Ω)",
            )
            melted["Step"] = melted["Step"].str.replace("_R_mean(Ohm)", "")
            records.append(melted)

        if not records:
            raise ValueError("No resistance curves matched the clustered cells.")

        self.res_cluster_df = pd.concat(records, ignore_index=True)
        return self.res_cluster_df

    def plot_resistance_3d(
        self,
        step: Literal["charge", "discharge"] = "charge",
        *,
        save_dir: Path | str | None = None,
        renderer: str = "notebook",
    ) -> Optional[Path]:
        """
        Plot a 3D scatter of Qmax vs SoC vs resistance for the given step.
        """
        if self.res_cluster_df is None:
            self.load_resistance_cluster_df()
        if self.qmax_table is None:
            self.fit()

        step_name = "Charge" if step.lower().startswith("c") else "Discharge"
        plot_df = self.res_cluster_df[self.res_cluster_df["Step"] == step_name].copy()
        if plot_df.empty:
            raise ValueError(f"No records for step={step_name}.")

        if step_name == "Charge":
            plot_df["Qmax_Ah"] = plot_df["cell"].map(self.qmax_table["Qmax_charge_Ah"])
            x_label = "Charge Qmax (Ah)"
            title = "Charge step: Qmax vs SoC vs Resistance, colored by cluster"
        else:
            plot_df["Qmax_Ah"] = plot_df["cell"].map(self.qmax_table["Qmax_discharge_Ah"])
            x_label = "Discharge Qmax (Ah)"
            title = "Discharge step: Qmax vs SoC vs Resistance, colored by cluster"

        fig = px.scatter_3d(
            plot_df,
            x="Qmax_Ah",
            y="SoC(%)",
            z="Resistance (Ω)",
            color="cluster",
            hover_data=["cell", "SoC(%)", "Resistance (Ω)", "Qmax_Ah"],
            title=title,
            labels={
                "Qmax_Ah": x_label,
                "SoC(%)": "State of Charge (%)",
                "Resistance (Ω)": "Resistance (Ω)",
                "cluster": "Cluster",
            },
        )
        fig.update_traces(marker=dict(size=4, opacity=0.8))
        fig.update_layout(
            scene=dict(
                xaxis=dict(title=x_label),
                yaxis=dict(title="SoC (%)"),
                zaxis=dict(title="Resistance (Ω)"),
            )
        )
        if renderer:
            fig.show(renderer=renderer)

        png_path: Optional[Path] = None
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            fname = f"resistance_vs_soc_calculated_clusters_3d_{step_name.lower()}.png"
            png_path = save_dir / fname
            fig.write_image(png_path, scale=2)
        return png_path


def main() -> None:
    clusterer = ResistanceClusterer(
        ohmic_output_dir=Path("/home/kcv/Desktop/terminal_voltage_calculation/post_processed_data/ohmic_resistance_calculated"),
    )
    qmax_clusters = clusterer.fit()
    print("Cluster distribution:")
    print(qmax_clusters["cluster"].value_counts().sort_index())
    print("\nMax Qmax per cluster:")
    print(clusterer.cluster_qmax_summary())
    out_dir = Path("/home/kcv/Desktop/terminal_voltage_calculation/results/ohmic_resistance")
    png_path = clusterer.plot_capacity_space(save_dir=out_dir)
    if png_path:
        print(f"\nSaved capacity scatter to: {png_path}")
    charge_png = clusterer.plot_resistance_3d("charge", save_dir=out_dir)
    if charge_png:
        print(f"Saved charge 3D scatter to: {charge_png}")
    discharge_png = clusterer.plot_resistance_3d("discharge", save_dir=out_dir)
    if discharge_png:
        print(f"Saved discharge 3D scatter to: {discharge_png}")


if __name__ == "__main__":
    main()
