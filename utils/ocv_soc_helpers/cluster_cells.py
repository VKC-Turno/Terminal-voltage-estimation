# cluster_cells.py  — class-based refactor

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.metrics.pairwise import cosine_similarity

from numpy import trapz
import plotly.express as px
import plotly.graph_objects as go
from sklearn.isotonic import IsotonicRegression



class ClusterCells:
    """
    PCA + KMeans clustering over cached mid-curves (SoC vs Voltage).

    Expected cache layout in CACHE_DIR:
      - soc_voltage_cache_bins{BIN}.npz   (key: cell_id -> np.array([SoC[], V[]]))
      - soc_meta_bins{BIN}.npz            (key: cell_id -> np.array([Qchg, Qdchg]))

    Usage:
        cc = ClusterCells("/content/drive/MyDrive/REPT_OCV_analysis", BIN=5.0, K=3, EMBED_DIMS=2)
        cc.fit()                      # loads cache, builds matrix, PCA, KMeans
        cc.plot_pca()                 # interactive Plotly scatter
        summary = cc.cluster_summary()
        pairs   = cc.pairwise_distinctions()
        peaks   = cc.peak_separation_by_soc()
        fig, df_means = cc.plot_cluster_means(save_png_path=".../mid_curves_by_cluster.png")
    """

    def __init__(self, CACHE_DIR, BIN: float, K: int, EMBED_DIMS: int = 2, random_state: int = 0):
        self.CACHE_DIR = Path(CACHE_DIR)
        self.BIN = float(BIN)
        self.K = int(K)
        self.EMBED_DIMS = int(EMBED_DIMS)
        self.random_state = int(random_state)

        # Will be populated in fit()
        self.CACHE = None
        self.META = None
        self.cells = None
        self.soc_grid = None
        self.volt_mat = None
        self.volt_mat_norm = None
        self.pca = None
        self.X_pca = None
        self.km = None
        self.labels = None

        # Derived per-cluster dict
        self.clusters = None  # {label: {idx, members, mean, std, cohesion_mV, centroid_pca}}

         # --- SoC↔Voltage mappers (lazy-built) ---
        self._soc_to_v = {}     # cluster -> callable(soc)->V
        self._v_to_soc = {}     # cluster -> callable(V)->soc
        self._mappers_built_for = None  # detect when clusters change

    # --------------------- core pipeline ---------------------

    def _load_cache(self):
        self.CACHE = np.load(self.CACHE_DIR / f"soc_voltage_cache_bins{self.BIN:g}.npz")
        self.META  = np.load(self.CACHE_DIR / f"soc_meta_bins{self.BIN:g}.npz")

    def _build_matrix(self):
        self.cells = sorted(self.CACHE.files, key=lambda x: int(x))
        self.soc_grid = self.CACHE[self.cells[0]][0]
        self.volt_mat = np.vstack([self.CACHE[c][1] for c in self.cells])

    def _embed(self):
        self.volt_mat_norm = StandardScaler().fit_transform(self.volt_mat)
        self.pca = PCA(n_components=self.EMBED_DIMS, random_state=self.random_state)
        self.X_pca = self.pca.fit_transform(self.volt_mat_norm)

    def _cluster(self):
        self.km = KMeans(n_clusters=self.K, random_state=self.random_state, n_init=20)
        self.labels = self.km.fit_predict(self.X_pca)

    def _build_cluster_dict(self):
        clusters = {}
        for g in sorted(np.unique(self.labels)):
            idx = np.where(self.labels == g)[0]
            members = [self.cells[i] for i in idx]
            sub = self.volt_mat[idx, :]
            mean_v = np.nanmean(sub, axis=0)
            std_v  = np.nanstd(sub, axis=0)
            diffs = sub - mean_v
            rms_each = np.sqrt(np.nanmean(diffs**2, axis=1))
            cohesion_mV = float(np.nanmean(rms_each) * 1000.0)
            centroid_pca = self.X_pca[idx].mean(axis=0)
            clusters[g] = dict(
                idx=idx,
                members=members,
                mean=mean_v,
                std=std_v,
                cohesion_mV=cohesion_mV,
                centroid_pca=centroid_pca,
            )
        self.clusters = clusters

    def fit(self):
        """Run the full pipeline (load → matrix → PCA → KMeans → cluster stats)."""
        self._load_cache()
        self._build_matrix()
        self._embed()
        self._cluster()
        self._build_cluster_dict()
        return self

    # --------------------- reporting & plots ---------------------

    def quality_metrics(self) -> dict:
        """Silhouette, Davies–Bouldin, Calinski–Harabasz on PCA embedding."""
        sil = silhouette_score(self.X_pca, self.labels)
        dbi = davies_bouldin_score(self.X_pca, self.labels)
        chi = calinski_harabasz_score(self.X_pca, self.labels)
        return dict(
            silhouette=sil,
            davies_bouldin=dbi,
            calinski_harabasz=chi,
            embed_dims=self.EMBED_DIMS,
        )

    def plot_pca(self, width=800, height=800, save_path: str | None = None):
        """Interactive PCA scatter with cluster colors, optionally saved to disk."""
        df_plot = pd.DataFrame({
            "Cell": self.cells,
            "PC1": self.X_pca[:, 0],
            "PC2": self.X_pca[:, 1] if self.EMBED_DIMS >= 2 else 0.0,
            "Cluster": self.labels
        })
        fig = px.scatter(
            df_plot,
            x="PC1", y="PC2",
            color=df_plot["Cluster"].astype(str),
            text="Cell",
            title=f"Cell Grouping (PCA {self.EMBED_DIMS}D + KMeans K={self.K})",
            color_discrete_sequence=px.colors.qualitative.Set1,
            width=width, height=height,
        )
        fig.update_traces(textposition="top center", textfont=dict(size=18))
        fig.update_layout(
            legend=dict(title="Cluster ID", font=dict(size=18)),
            xaxis=dict(title=dict(text="PC1", font=dict(size=20))),
            yaxis=dict(title=dict(text="PC2", font=dict(size=20))),
            title=dict(font=dict(size=20)),
        )

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fig.write_image(save_path.as_posix(), format="png", scale=2)
                print(f"PCA scatter saved to {save_path}")
            except Exception as e:
                print(f"Could not save PCA scatter to {save_path}: {e}. Install 'kaleido' for static export.")

        fig.show()
        return fig

    def cluster_summary(self) -> pd.DataFrame:
        """One row per cluster with size and cohesion (RMS mV)."""
        rows = []
        for g, c in self.clusters.items():
            rows.append(dict(
                Cluster=g,
                n_members=len(c["members"]),
                Cohesion_RMS_mV=round(c["cohesion_mV"], 2),
            ))
        df = pd.DataFrame(rows).sort_values("Cluster").reset_index(drop=True)
        return df

    def pairwise_distinctions(self) -> pd.DataFrame:
        """
        For each pair of clusters: RMS dV (mV), area (V·%SoC), max dV (mV),
        cosine similarity, PCA centroid distance.
        """
        rows = []
        gids = list(self.clusters.keys())
        for i in range(len(gids)):
            for j in range(i + 1, len(gids)):
                gi, gj = gids[i], gids[j]
                mi, mj = self.clusters[gi]["mean"], self.clusters[gj]["mean"]
                d_rms = float(np.sqrt(np.nanmean((mi - mj) ** 2)) * 1000.0)
                area = float(trapz(np.abs(mi - mj), self.soc_grid))  # V·%SoC
                d_max = float(np.nanmax(np.abs(mi - mj)) * 1000.0)
                cos = float(cosine_similarity(mi.reshape(1, -1), mj.reshape(1, -1))[0, 0])
                d_pca = float(np.linalg.norm(self.clusters[gi]["centroid_pca"] -
                                             self.clusters[gj]["centroid_pca"]))
                rows.append(dict(
                    GroupA=gi, GroupB=gj,
                    RMS_dV_mV=round(d_rms, 2),
                    Area_VpctSoC=round(area, 3),
                    Max_dV_mV=round(d_max, 2),
                    Cosine_Similarity=round(cos, 4),
                    PCA_Centroid_Dist=round(d_pca, 3),
                ))
        return pd.DataFrame(rows).sort_values(["GroupA", "GroupB"]).reset_index(drop=True)

    def peak_separation_by_soc(self) -> pd.DataFrame:
        """SoC (%) where each cluster pair differs most, and that peak ΔV (mV)."""
        rows = []
        gids = list(self.clusters.keys())
        for i in range(len(gids)):
            for j in range(i + 1, len(gids)):
                gi, gj = gids[i], gids[j]
                vi, vj = self.clusters[gi]["mean"], self.clusters[gj]["mean"]
                absdiff = np.abs(vi - vj)
                kmax = int(np.nanargmax(absdiff))
                rows.append(dict(
                    GroupA=gi, GroupB=gj,
                    Peak_SoC_percent=float(self.soc_grid[kmax]),
                    Peak_dV_mV=float(absdiff[kmax] * 1000.0),
                ))
        return pd.DataFrame(rows).sort_values(["GroupA", "GroupB"]).reset_index(drop=True)

    def plot_cluster_means(self, save_png_path: str | None = None, width=900, height=600):
        """
        Plot faint individual mid-curves + bold mean ±1σ per cluster (Plotly).
        Returns (fig, df_means) where df_means has SoC and per-cluster mean/std columns.
        """
        palette = px.colors.qualitative.Set2 + px.colors.qualitative.Set1
        fig = go.Figure()

        # Individuals (faint)
        for g, data in self.clusters.items():
            color = palette[g % len(palette)]
            for i, cell in zip(data["idx"], data["members"]):
                qchg, qdch = self.META[cell]
                fig.add_trace(go.Scatter(
                    x=self.soc_grid, y=self.volt_mat[i, :],
                    mode="lines",
                    line=dict(color=color, width=1),
                    opacity=0.25,
                    name=f"Cell {cell}",
                    legendgroup=f"grp{g}",
                    showlegend=False,
                    hovertemplate=(
                        f"Cluster {g} — Cell {cell}<br>"
                        "SoC: %{x:.1f}%<br>"
                        "V: %{y:.4f} V<br>"
                        f"Cmax: {qchg:.2f} Ah<br>"
                        f"Dmax: {qdch:.2f} Ah<extra></extra>"
                    )
                ))

        # Mean ±1σ
        for g, data in self.clusters.items():
            color = palette[g % len(palette)]
            mean_v, std_v = data["mean"], data["std"]

            # shaded band
            fig.add_trace(go.Scatter(
                x=np.r_[self.soc_grid, self.soc_grid[::-1]],
                y=np.r_[mean_v - std_v, (mean_v + std_v)[::-1]],
                fill="toself",
                fillcolor="rgba(0,0,0,0.07)",
                line=dict(width=0),
                hoverinfo="skip",
                name=f"Cluster {g} ±1σ",
                legendgroup=f"grp{g}",
                showlegend=False
            ))
            # mean line
            fig.add_trace(go.Scatter(
                x=self.soc_grid, y=mean_v,
                mode="lines",
                line=dict(color=color, width=3),
                name=f"Cluster {g} mean (n={len(data['members'])})",
                legendgroup=f"grp{g}",
                hovertemplate="SoC: %{x:.1f}%<br>V: %{y:.4f} V<extra>Cluster mean</extra>"
            ))

        fig.update_layout(
            title=f"Mid-curves by Cluster — individuals + mean ±1σ (bins {self.BIN:g}%)",
            xaxis_title="SoC (%)",
            yaxis_title="Voltage (V)",
            template="plotly_white",
            hovermode="x unified",
            xaxis=dict(range=[0, 100]),
            legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
            margin=dict(l=60, r=30, t=60, b=100),
            width=width, height=height,
        )

        if save_png_path:
            # scale = dpi/96; you can tweak if you want a specific dpi
            fig.write_image(save_png_path, scale=160/96)

        # Build a wide table of means/stds
        df = pd.DataFrame({"SoC(%)": self.soc_grid})
        for g, data in self.clusters.items():
            df[f"Cluster_{g}_mean(V)"] = data["mean"]
            df[f"Cluster_{g}_std(V)"]  = data["std"]

        fig.show()
        return fig, df

    # --------------------- convenience bundle ---------------------

    def full_report(self, print_console: bool = True):
        """
        Return (metrics, summary_df, pairs_df, peaks_df).
        Optionally print a human-readable console report.
        """
        mets = self.quality_metrics()
        summary = self.cluster_summary()
        pairs = self.pairwise_distinctions()
        peaks = self.peak_separation_by_soc()

        if print_console:
            print(f"\n=== Cluster Quality Metrics (on PCA {mets['embed_dims']}D) ===")
            print(f"Silhouette Score:        {mets['silhouette']:.3f}   (higher is better; ~>0.5 strong)")
            print(f"Davies–Bouldin Index:    {mets['davies_bouldin']:.3f}   (lower is better)")
            print(f"Calinski–Harabasz Index: {mets['calinski_harabasz']:.1f}   (higher is better)")

            print("\n=== Cluster Summary ===")
            print(summary.to_string(index=False))

            print("\n=== Pairwise Group Distinction ===")
            print(pairs.to_string(index=False))

            print("\n=== Peak Separation by SoC (where groups differ most) ===")
            print(peaks.to_string(index=False))

        return mets, summary, pairs, peaks
    
    def voltage_at_soc_by_cluster(self, soc_pct):
        """
        Compute voltage statistics at given SoC percentage(s) for each cluster.

        Parameters
        ----------
        soc_pct : float | Iterable[float]
            Target SoC percentage(s) in [0, 100]. Values not exactly on the grid
            are handled via linear interpolation.

        Returns
        -------
        pandas.DataFrame
            Long-format table with columns:
            ['Cluster', 'SoC(%)', 'Mean_V(V)', 'Std_V(V)', 'n_members']
        """
        if self.clusters is None:
            raise RuntimeError("Call fit() first.")

        # normalize input -> 1D numpy array
        if np.isscalar(soc_pct):
            soc_targets = np.array([float(soc_pct)], dtype=float)
        else:
            soc_targets = np.asarray(list(soc_pct), dtype=float)

        # clip just to be safe, but keep NaN for values completely outside range
        smin, smax = float(self.soc_grid.min()), float(self.soc_grid.max())
        # we’ll mask values outside grid to return NaN later
        outside_mask = (soc_targets < smin) | (soc_targets > smax)

        rows = []
        for g, info in self.clusters.items():
            idx = info["idx"]              # indices of members in self.volt_mat
            sub = self.volt_mat[idx, :]    # (n_members x n_soc_points)

            # interpolate each member at requested SoC(s)
            # np.interp is 1D, so we loop over members; n is small so this is fine
            interp_vals = []
            for r in sub:
                vals = np.interp(soc_targets, self.soc_grid, r, left=np.nan, right=np.nan)
                interp_vals.append(vals)
            interp_vals = np.vstack(interp_vals)  # (n_members x n_targets)

            mean_v = np.nanmean(interp_vals, axis=0)
            std_v  = np.nanstd(interp_vals, axis=0)

            # set NaN where target is outside grid (if any)
            if outside_mask.any():
                mean_v = mean_v.astype(float)
                std_v  = std_v.astype(float)
                mean_v[outside_mask] = np.nan
                std_v[outside_mask]  = np.nan

            for s, m, sd in zip(soc_targets, mean_v, std_v):
                rows.append({
                    "Cluster": int(g),
                    "SoC(%)": float(s),
                    "Mean_V(V)": float(m) if np.isfinite(m) else np.nan,
                    "Std_V(V)": float(sd) if np.isfinite(sd) else np.nan,
                    "n_members": int(len(idx)),
                })

        df = pd.DataFrame(rows).sort_values(["Cluster", "SoC(%)"]).reset_index(drop=True)
        return df
    # ========= SoC ↔ Voltage mappers =========

    @staticmethod
    def _make_inverse_monotone(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Given (monotone) mapping x->y, return (y_unique, mean(x)|y).
        This safely inverts flat segments by averaging x where y is identical.
        """
        y = np.asarray(y)
        x = np.asarray(x)
        yu, inv = np.unique(y, return_inverse=True)
        x_sum = np.bincount(inv, weights=x)
        cnt   = np.bincount(inv)
        x_avg = x_sum / np.maximum(cnt, 1)
        return yu, x_avg

    def _ensure_soc_voltage_mappers(self) -> None:
        """
        (Re)build SOC→V and V→SOC callables per cluster if needed.
        Uses isotonic regression to enforce monotone V(SOC) and a
        flat-aware inverse.
        """
        # Need curves and clusters first
        if self.clusters is None or self.soc_grid is None:
            raise RuntimeError("Call fit() before using SoC↔Voltage mappers.")

        # Rebuild only if cluster dict identity changed (or first time)
        if self._mappers_built_for == id(self.clusters):
            return

        self._soc_to_v.clear()
        self._v_to_soc.clear()

        s_full = np.asarray(self.soc_grid, dtype=float)

        for g, data in self.clusters.items():
            v_mean = np.asarray(data["mean"], dtype=float)

            m = np.isfinite(s_full) & np.isfinite(v_mean)
            s = s_full[m]
            v = v_mean[m]
            if s.size < 2:
                continue
            order = np.argsort(s)
            s, v = s[order], v[order]

            # Monotone fit V(SOC)
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
            v_mono = iso.fit_transform(s, v)

            # Forward SOC->V
            s_min, s_max = float(s.min()), float(s.max())
            def fwd_factory(s_grid, v_grid, s_min=s_min, s_max=s_max):
                def f(soc_query):
                    x = np.asarray(soc_query, dtype=float)
                    return np.interp(np.clip(x, s_min, s_max), s_grid, v_grid)
                return f

            # Inverse V->SOC (handle flats)
            v_unique, s_for_v = self._make_inverse_monotone(s, v_mono)
            v_min, v_max = float(v_unique.min()), float(v_unique.max())
            def inv_factory(v_grid, s_grid, v_min=v_min, v_max=v_max):
                def f(v_query):
                    x = np.asarray(v_query, dtype=float)
                    return np.interp(np.clip(x, v_min, v_max), v_grid, s_grid)
                return f

            self._soc_to_v[g] = fwd_factory(s, v_mono)
            self._v_to_soc[g] = inv_factory(v_unique, s_for_v)

        self._mappers_built_for = id(self.clusters)

    def voltage_from_soc(self, cluster: int, soc):
        """
        Predict voltage at a given SoC (%) for a cluster.
        Accepts scalar or array; returns scalar for scalar input.
        """
        self._ensure_soc_voltage_mappers()
        if cluster not in self._soc_to_v:
            raise KeyError(f"Cluster {cluster} not found. Available: {sorted(self._soc_to_v.keys())}")
        v = self._soc_to_v[cluster](soc)
        return float(v) if np.isscalar(soc) else v

    def soc_from_voltage(self, cluster: int, voltage):
        """
        Estimate SoC (%) for a given voltage for a cluster.
        Accepts scalar or array; returns scalar for scalar input.
        """
        self._ensure_soc_voltage_mappers()
        if cluster not in self._v_to_soc:
            raise KeyError(f"Cluster {cluster} not found. Available: {sorted(self._v_to_soc.keys())}")
        s = self._v_to_soc[cluster](voltage)
        return float(s) if np.isscalar(voltage) else s
    
    def capacities_by_cluster(self) -> pd.DataFrame:
        """
        Return a table with one row per cell:
        ['Cell','Cluster','Qchg_abs(Ah)','Qdchg_abs(Ah)'].
        """
        if self.META is None or self.labels is None or self.cells is None:
            raise RuntimeError("Call fit() first.")

        rows = []
        for i, cell in enumerate(self.cells):
            qchg, qdchg = self.META[cell]  # from soc_meta_bins*.npz
            rows.append(dict(
                Cell=str(cell),
                Cluster=int(self.labels[i]),
                Qchg_abs_Ah=float(abs(qchg)),
                Qdchg_abs_Ah=float(abs(qdchg)),
            ))
        df = pd.DataFrame(rows).sort_values(["Cluster","Cell"]).reset_index(drop=True)
        return df
    def capacity_cluster_summary(self) -> pd.DataFrame:
        """
        Cluster-wise summary stats for abs capacities.
        Returns columns:
        Cluster, n, Qchg_mean, Qchg_std, Qchg_min, Qchg_max, Qdchg_mean, ...
        """
        df = self.capacities_by_cluster()
        agg = df.groupby("Cluster").agg(
            n=("Cell","count"),
            Qchg_mean=("Qchg_abs_Ah","mean"),
            Qchg_std =("Qchg_abs_Ah","std"),
            Qchg_min =("Qchg_abs_Ah","min"),
            Qchg_max =("Qchg_abs_Ah","max"),
            Qdchg_mean=("Qdchg_abs_Ah","mean"),
            Qdchg_std =("Qdchg_abs_Ah","std"),
            Qdchg_min =("Qdchg_abs_Ah","min"),
            Qdchg_max =("Qdchg_abs_Ah","max"),
        ).reset_index()
        return agg
    
    def capacity_separability(self) -> pd.DataFrame:
        """
        Pairwise separability of clusters using capacities (Cohen's d).
        Returns rows for each (A,B) with d for charge and discharge and a
        simple linear-separability score in the 2D space (Qchg,Qdchg).
        """
        df = self.capacities_by_cluster()
        groups = {g: sub for g, sub in df.groupby("Cluster")}
        gids = sorted(groups.keys())

        def cohens_d(a, b):
            a = np.asarray(a, float); b = np.asarray(b, float)
            na, nb = len(a), len(b)
            sa2, sb2 = np.var(a, ddof=1), np.var(b, ddof=1)
            sp = np.sqrt(((na-1)*sa2 + (nb-1)*sb2) / max(na+nb-2, 1))
            if sp == 0: 
                return np.nan
            return (np.nanmean(a) - np.nanmean(b)) / sp

        rows = []
        # simple linear separability: distance between centroids / pooled std in 2D
        for i in range(len(gids)):
            for j in range(i+1, len(gids)):
                gi, gj = gids[i], gids[j]
                Ai, Aj = groups[gi], groups[gj]
                d_chg  = cohens_d(Ai["Qchg_abs_Ah"].values,  Aj["Qchg_abs_Ah"].values)
                d_dchg = cohens_d(Ai["Qdchg_abs_Ah"].values, Aj["Qdchg_abs_Ah"].values)

                # 2D separability
                ci = np.array([Ai["Qchg_abs_Ah"].mean(),  Ai["Qdchg_abs_Ah"].mean()])
                cj = np.array([Aj["Qchg_abs_Ah"].mean(),  Aj["Qdchg_abs_Ah"].mean()])
                Si = np.cov(np.c_[Ai["Qchg_abs_Ah"], Ai["Qdchg_abs_Ah"]].T)
                Sj = np.cov(np.c_[Aj["Qchg_abs_Ah"], Aj["Qdchg_abs_Ah"]].T)
                # pooled variance (trace) as scale
                pooled_trace = np.trace(Si) + np.trace(Sj)
                sep2d = np.linalg.norm(ci - cj) / np.sqrt(pooled_trace) if pooled_trace > 0 else np.nan

                rows.append(dict(
                    GroupA=int(gi), GroupB=int(gj),
                    Cohens_d_Qchg=round(float(d_chg), 3),
                    Cohens_d_Qdchg=round(float(d_dchg), 3),
                    LinearSep_2D=round(float(sep2d), 3),
                ))
        return pd.DataFrame(rows)
    
    def plot_capacity_scatter(self):
        """
        Scatter of abs capacities colored by cluster.
        """
        import plotly.express as px
        df = self.capacities_by_cluster()
        fig = px.scatter(
            df, x="Qchg_abs_Ah", y="Qdchg_abs_Ah",
            color=df["Cluster"].astype(str),
            text="Cell",
            labels={"Qchg_abs_Ah":"Abs Qmax Charge (Ah)", "Qdchg_abs_Ah":"Abs Qmax Discharge (Ah)", "Cluster":"Cluster"},
            title="Capacity space: |Qchg|max vs |Qdchg|max by cluster",
            color_discrete_sequence=px.colors.qualitative.Set1
        )
        fig.update_traces(textposition="top center")
        fig.show()
        return fig

    def plot_capacity_boxes(self):
        """
        Box/violin plots of abs capacities per cluster.
        """
        import plotly.express as px
        df = self.capacities_by_cluster()
        df_long = pd.melt(
            df, id_vars=["Cell","Cluster"],
            value_vars=["Qchg_abs_Ah","Qdchg_abs_Ah"],
            var_name="Metric", value_name="Capacity(Ah)"
        )
        fig = px.violin(
            df_long, x=df_long["Cluster"].astype(str), y="Capacity(Ah)", color="Metric",
            box=True, points="all", hover_data=["Cell"],
            title="Abs capacities by cluster (violin + box)",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(xaxis_title="Cluster")
        # fig.show()
        return fig
    
    # ---------- Capacity-space (|Qchg|, |Qdchg|) helper tables ----------
    def _capacity_centroids(self):
        """
        Build and cache centroids in 2D capacity space (|Qchg|, |Qdchg|).
        Creates:
            self._cap_gids      -> sorted list of cluster ids (length G)
            self._cap_centroids -> ndarray shape (G, 2) with [Qchg_abs_mean, Qdchg_abs_mean]
            self._cap_counts    -> ndarray shape (G,) number of members
        """
        if self.META is None or self.labels is None or self.cells is None:
            raise RuntimeError("Call fit() first.")

        rows = []
        for i, cell in enumerate(self.cells):
            qchg, qdchg = self.META[cell]
            rows.append((int(self.labels[i]), float(abs(qchg)), float(abs(qdchg))))

        df = pd.DataFrame(rows, columns=["Cluster", "Qchg_abs", "Qdchg_abs"])
        grp = df.groupby("Cluster")
        gids = sorted(grp.groups.keys())
        centroids = np.vstack([
            [grp.get_group(g)["Qchg_abs"].mean(), grp.get_group(g)["Qdchg_abs"].mean()]
            for g in gids
        ])
        counts = np.array([grp.size()[g] for g in gids], dtype=int)

        self._cap_gids = gids
        self._cap_centroids = centroids  # (G,2)
        self._cap_counts = counts        # (G,)

    def predict_cluster_from_capacity(self, Qchg, Qdchg, return_all: bool = False):
        """
        Predict cluster from (|Qchg|max, |Qdchg|max).
        Parameters
        ----------
        Qchg, Qdchg : float or array-like
            Absolute max capacities (Ah). If not absolute, we take abs().
        return_all : bool
            If False (default): return an array (or scalar) of predicted cluster ids.
            If True: return a pandas.DataFrame with distances to each cluster,
                     predicted cluster, and decision margin.

        Returns
        -------
        np.ndarray | int | pandas.DataFrame
        """
        # ensure centroids
        if not hasattr(self, "_cap_centroids"):
            self._capacity_centroids()

        # prepare inputs
        q1 = np.atleast_1d(np.abs(np.asarray(Qchg, dtype=float)))
        q2 = np.atleast_1d(np.abs(np.asarray(Qdchg, dtype=float)))
        if q1.shape != q2.shape:
            raise ValueError("Qchg and Qdchg must have the same shape.")

        X = np.c_[q1, q2]  # (N,2)
        C = self._cap_centroids  # (G,2)

        # Euclidean distances to centroids
        # d_ij = ||X_i - C_j||_2
        dists = np.sqrt(((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2))  # (N,G)
        j_star = np.argmin(dists, axis=1)  # chosen centroid index
        pred_clusters = np.array([self._cap_gids[j] for j in j_star], dtype=int)

        if not return_all:
            # return scalar when scalar input
            return int(pred_clusters[0]) if np.isscalar(Qchg) else pred_clusters

        # Build a friendly DataFrame with distances, prediction & margin
        cols = [f"dist_to_cluster_{g}" for g in self._cap_gids]
        df_out = pd.DataFrame(dists, columns=cols)
        df_out["pred_cluster"] = pred_clusters

        # decision margin: (d2 - d1) / max(d1, 1e-9) → larger = more confident
        sorted_d = np.sort(dists, axis=1)
        margin = (sorted_d[:, 1] - sorted_d[:, 0]) / np.maximum(sorted_d[:, 0], 1e-9)
        df_out["margin"] = margin
        df_out["Qchg_abs_Ah"] = q1
        df_out["Qdchg_abs_Ah"] = q2
        return df_out

    def capacity_classifier_summary(self) -> pd.DataFrame:
        """
        Return a summary table of centroids and counts in capacity space.
        Columns: Cluster, n, Qchg_abs_mean, Qdchg_abs_mean
        """
        if not hasattr(self, "_cap_centroids"):
            self._capacity_centroids()

        return pd.DataFrame({
            "Cluster": self._cap_gids,
            "n": self._cap_counts,
            "Qchg_abs_mean(Ah)": self._cap_centroids[:, 0],
            "Qdchg_abs_mean(Ah)": self._cap_centroids[:, 1],
        }).sort_values("Cluster").reset_index(drop=True)

    






