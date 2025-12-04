"""
Estimate resistance vs SoC for each cluster so we can predict resistance
for a new cell once its cluster ID and SoC are known.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .cluster_cells import ResistanceClusterer

Step = Literal["charge", "discharge"]


@dataclass
class ResistanceModel:
    """
    Build mean resistance-vs-SoC curves per cluster (charge/discharge).
    Prediction is then simple interpolation along the stored curve.
    """

    ohmic_output_dir: Path
    n_clusters: int = 3
    random_state: int = 0
    _clusterer: ResistanceClusterer | None = field(default=None, init=False, repr=False)
    _curves: Dict[Tuple[Step, int], Tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )

    def _ensure_clusterer(self) -> ResistanceClusterer:
        if self._clusterer is None:
            self._clusterer = ResistanceClusterer(
                ohmic_output_dir=self.ohmic_output_dir,
                n_clusters=self.n_clusters,
                random_state=self.random_state,
            )
        return self._clusterer

    def fit(self) -> None:
        """
        Train clusterer (if needed) and compute mean resistance curves per cluster.
        """
        clusterer = self._ensure_clusterer()
        clusterer.fit()
        df = clusterer.load_resistance_cluster_df()

        grouped = (
            df.groupby(["Step", "cluster", "SoC(%)"])["Resistance (Ω)"]
            .mean()
            .reset_index()
        )

        self._curves.clear()
        for (step_name, cluster_id), sub in grouped.groupby(["Step", "cluster"]):
            step_key: Step = "charge" if step_name.lower().startswith("c") else "discharge"
            sub = sub.sort_values("SoC(%)")
            soc = sub["SoC(%)"].to_numpy()
            res = sub["Resistance (Ω)"].to_numpy()
            self._curves[(step_key, int(cluster_id))] = (soc, res)

    def predict(self, cluster_id: int, soc_pct: float, step: Step = "charge") -> float:
        """
        Predict resistance (Ohm) for a given SoC (%) and cluster/step.
        """
        if not self._curves:
            self.fit()

        key = (step, int(cluster_id))
        if key not in self._curves:
            raise ValueError(f"No curve for cluster {cluster_id} step {step}")

        soc, res = self._curves[key]
        if soc.size == 0:
            raise ValueError(f"Empty curve for cluster {cluster_id} step {step}")

        # Clamp SoC to range; np.interp handles extrapolation if left/right provided.
        soc_clamped = np.clip(soc_pct, soc.min(), soc.max())
        pred = float(np.interp(soc_clamped, soc, res))
        return pred

    def predict_series(
        self, cluster_id: int, soc_series: pd.Series, step: Step = "charge"
    ) -> pd.Series:
        """
        Vectorized helper: apply predict() across a pandas Series of SoC values.
        """
        return soc_series.apply(lambda s: self.predict(cluster_id, float(s), step))


def main() -> None:
    model = ResistanceModel(
        ohmic_output_dir=Path(
            "/home/kcv/Desktop/terminal_voltage_calculation/post_processed_data/ohmic_resistance_calculated"
        ),
        n_clusters=3,
    )
    model.fit()
    example_cluster = 0
    example_soc = 60.0
    print(
        f"Predicted charge resistance for cluster {example_cluster} at {example_soc}% SoC:"
        f" {model.predict(example_cluster, example_soc, step='charge'):.4f} Ω"
    )


if __name__ == "__main__":
    main()
