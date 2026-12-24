import io, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import mapclassify
from matplotlib.patches import Patch

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
AEA = "+proj=aea +lat_1=25 +lat_2=35 +lat_0=30 +lon_0=70 +datum=WGS84 +units=m"

hh = pd.read_csv(BASE + "pslm_hh_subset.csv")
raw = urllib.request.urlopen(BASE + "geo/pak_districts_pslm2019.gpkg").read()
m = gpd.read_file(io.BytesIO(raw)).to_crs(AEA)

n = hh.groupby("dist_code").size()
d = hh.dropna(subset=["fies_raw"])
for cut in [4, 5]:
    d = d.assign(fi=(d.fies_raw >= cut).astype(float))
    shares = d.groupby("dist_code")[["fi", "hhweight"]].apply(
        lambda g: 100 * np.average(g.fi, weights=g.hhweight))
    m[f"share{cut}"] = m.dist_code.map(shares)
m["n"] = m.dist_code.map(n)

have = m.share4.notna()
small = m[m.n < 50].representative_point()
colors = plt.cm.YlOrRd(np.linspace(0.1, 0.9, 5))
focus = m.index[m.dist_code == 101][0]   # Abbottabad

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax, cut in zip(axes, [4, 5]):
    values = m.loc[have, f"share{cut}"]
    fj = mapclassify.FisherJenks(values, k=5)
    edges = [values.min()] + list(fj.bins)
    m[~have].plot(ax=ax, color="lightgrey", edgecolor="white", linewidth=0.3)
    m[have].plot(ax=ax, color=colors[fj.yb], edgecolor="white", linewidth=0.3)
    ax.scatter(small.x, small.y, marker="x", color="black", s=22)
    m.loc[[focus]].boundary.plot(ax=ax, color="blue", linewidth=1.8)
    for area in m[~have].itertuples():
        pt = area.geometry.representative_point()
        dx = 28 if area.district == "Azad Jammu and Kashmir" else 0
        ax.annotate("not\nsurveyed", (pt.x, pt.y), xytext=(dx, 0), textcoords="offset points",
                    ha="center", va="center", fontsize=6)
    keys = [Patch(color=colors[i], label=f"{edges[i]:.1f} to {edges[i+1]:.1f}%") for i in range(5)]
    keys.append(Patch(color="lightgrey", label="not surveyed"))
    keys.append(plt.Line2D([], [], marker="x", ls="", color="black", label="fewer than 50 households"))
    keys.append(Patch(facecolor="none", edgecolor="blue", label="Abbottabad"))
    ax.legend(handles=keys, title="Food insecure (%)", loc="upper left", fontsize=8, frameon=False)
    ax.set_title(f"Food insecure if FIES score is {cut} or more")
    ax.set_axis_off()

    position = values.index.get_loc(focus)
    print(f"cut {cut} breaks:", [round(float(v), 1) for v in edges])
    print(f"cut {cut} Abbottabad: share {values[focus]:.1f}, class {fj.yb[position] + 1}, counts {list(fj.counts)}")

fig.suptitle("Food-insecure households by district, Pakistan, 2019-20 (Fisher-Jenks, 5 classes)\n"
             "Source: PSLM 2019-20 · Albers equal-area projection")
plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.savefig(FIG / "d1_threshold_4_vs_5.svg")
