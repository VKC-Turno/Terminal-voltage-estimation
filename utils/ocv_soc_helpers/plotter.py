import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from pathlib import Path

def plot_mid_curves( soc_bin_size,CACHE_DIR):
    cache_path = CACHE_DIR / f"soc_voltage_cache_bins{soc_bin_size:g}.npz"
    meta_path  = CACHE_DIR / f"soc_meta_bins{soc_bin_size:g}.npz"

    # Fallback: if specific bin cache not found, try legacy filenames
    if not cache_path.exists() or not meta_path.exists():
        cache_path = CACHE_DIR / "soc_voltage_cache.npz"
        meta_path  = CACHE_DIR / "soc_meta.npz"

    if not cache_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Could not find cache files in {CACHE_DIR}. "
            f"Tried: {CACHE_DIR/'soc_voltage_cache_bins{:.0f}.npz'.format(soc_bin_size)} "
            f"& {CACHE_DIR/'soc_meta_bins{:.0f}.npz'.format(soc_bin_size)} and legacy names."
        )

    CACHE = np.load(cache_path, allow_pickle=False)
    META  = np.load(meta_path, allow_pickle=False)

    fig = go.Figure()

    palette = [
        "#1f77b4","#ff7f0e","#2ca02c","#741081","#9467bd",
        "#8c564b","#e377c2","#d33a3a","#bcbd22","#1bc4d6"
    ]

    # Sort numeric-like keys robustly
    def _as_int(k):
        try:
            return int(k)
        except Exception:
            return k

    for i, k in enumerate(sorted(CACHE.files, key=_as_int)):
        soc, v = CACHE[k]      # [2 x N] -> soc, voltage
        qchg, qdch = META[k]   # [Qchg, Qdchg]

        fig.add_trace(go.Scatter(
            x=soc, y=v, mode="lines",
            name=f"{k} — C:{qchg:.2f} Ah, D:{qdch:.2f} Ah",
            line=dict(width=2, color=palette[i % len(palette)]),
            hovertemplate=(
                "Cell %{meta}<br>"
                "SoC: %{x:.1f}%<br>"
                "V: %{y:.4f} V<br>"
                "Cmax: %{customdata[0]:.2f} Ah<br>"
                "Dmax: %{customdata[1]:.2f} Ah"
                "<extra></extra>"
            ),
            meta=str(k),
            customdata=np.column_stack([
                np.full_like(soc, qchg, dtype=float),
                np.full_like(soc, qdch, dtype=float),
            ]),
        ))

    title_bin = f"(bins {soc_bin_size:g}%)" if f"bins{soc_bin_size:g}" in cache_path.name else "(legacy cache)"
    fig.update_layout(
        title=f"Mid-curve (Charge/Discharge Averaged) {title_bin}",
        xaxis_title="SoC (%)",
        yaxis_title="Voltage (V)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=60, r=20, t=60, b=90),
        xaxis=dict(range=[0, 100]),
    )

    # Always attempt to save a PNG for sharing outside the notebook/CLI.
    png_path = CACHE_DIR / f"mid_curve_bins{soc_bin_size:g}.png"
    try:
        fig.write_image(png_path.as_posix(), format="png", scale=2)
        print(f"Saved PNG: {png_path}")
    except Exception as e:
        print(f"Could not save PNG due to: {e}. Install 'kaleido' to enable static image export.")

    # # Try to show; if the environment blocks it, save HTML instead.
    # try:
    #     fig.show()
    # except Exception as e:
    #     out_html = CACHE_DIR / f"mid_curve_bins{soc_bin_size:g}.html"
    #     fig.write_html(out_html.as_posix(), include_plotlyjs="cdn", auto_open=True)
    #     print(f"Rendered to HTML instead due to: {e}\nSaved: {out_html}")


    
