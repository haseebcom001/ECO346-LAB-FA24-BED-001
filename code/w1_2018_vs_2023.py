import io, urllib.request
from pathlib import Path
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

solar = pd.read_csv(BASE + "external/owid_energy_solar.csv")
raw = urllib.request.urlopen(BASE + "geo/world_ne110.gpkg").read()
world = gpd.read_file(io.BytesIO(raw))
world = world[world.ADMIN != "Antarctica"].to_crs("EPSG:8857")

solar = solar[solar.iso_code.notna() & ~solar.iso_code.astype(str).str.startswith("OWID_")]
maps = {}
for year in [2018, 2023]:
    x = solar[(solar.year == year) & solar.solar_share_elec.notna()]
    maps[year] = world.merge(x[["iso_code", "solar_share_elec"]], left_on="ISO_A3_EH", right_on="iso_code", how="left")
    print(year, "map units with a value:", maps[year].solar_share_elec.notna().sum())
    print(year, "Aruba:", x[x.iso_code == "ABW"].solar_share_elec.tolist())

vmax = max(m.solar_share_elec.max() for m in maps.values())
print("shared colour limits: 0 to", vmax)

fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")
for ax, (year, m) in zip(axes, maps.items()):
    m.plot(column="solar_share_elec", cmap="YlOrRd", vmin=0, vmax=vmax, ax=ax,
           edgecolor="white", linewidth=0.3, missing_kwds={"color": "lightgrey"})
    ax.set_title(str(year))
    ax.set_axis_off()
axes[0].legend(handles=[Patch(color="lightgrey", label="No data")], loc="lower left", frameon=False)
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, vmax), "YlOrRd"), ax=axes, orientation="horizontal",
             shrink=0.4, label="Solar share of electricity generation (%)")
fig.suptitle("Solar share of electricity generation, 2018 and 2023\n"
             "Source: Our World in Data (Ember) · Projection: Equal Earth (EPSG:8857)")
plt.savefig(FIG / "w1_2018_vs_2023.svg")
