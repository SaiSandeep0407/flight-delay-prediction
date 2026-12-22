"""Step 2 - Exploratory data analysis with figures.

Reads data/clean/flights_combined.parquet.
Writes reports/figures/*.png and reports/eda_stats.json.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.makedirs("reports/figures", exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 130

df = pd.read_parquet("data/clean/flights_combined.parquet")
flew = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].copy()
stats = {}

# ---------------------------------------------------------------- 1. target
vc = flew["ARR_DEL15"].value_counts().sort_index()
delay_rate = float(flew["ARR_DEL15"].mean())
stats["overall"] = {
    "flights_completed": int(len(flew)),
    "on_time": int(vc.get(0, 0)),
    "delayed": int(vc.get(1, 0)),
    "delay_rate": round(delay_rate, 4),
    "delay_pct": round(100 * delay_rate, 2),
}
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["On time (0)", "Delayed (1)"], vc.values, color=["#4c72b0", "#c44e52"])
for b, v in zip(bars, vc.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({100*v/len(flew):.1f}%)",
            ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, vc.max() * 1.18)
ax.set_title("Arrival delay target (ARR_DEL15), completed flights")
ax.set_ylabel("Flights")
fig.tight_layout()
fig.savefig("reports/figures/fig01_target_distribution.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. airline
air = (flew.groupby("OP_UNIQUE_CARRIER", observed=True)["ARR_DEL15"]
       .agg(["mean", "count"]).sort_values("mean", ascending=False))
stats["by_airline"] = {str(k): {"delay_rate": round(float(r["mean"]), 4),
                                "flights": int(r["count"])}
                       for k, r in air.iterrows()}
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=air["mean"] * 100, y=[str(i) for i in air.index],
            hue=[str(i) for i in air.index], legend=False, ax=ax, palette="rocket")
for i, (rate, cnt) in enumerate(zip(air["mean"], air["count"])):
    ax.text(rate * 100 + 0.15, i, f"{cnt/1e3:.0f}k flights", va="center", fontsize=8)
ax.axvline(delay_rate * 100, color="black", ls="--", lw=1)
ax.set_xlabel("Delayed flights (% of flights)")
ax.set_ylabel("Carrier code")
ax.set_title("Arrival delay rate by airline")
ax.set_xlim(0, air["mean"].max() * 100 + 5)
fig.tight_layout()
fig.savefig("reports/figures/fig02_delay_by_airline.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. airports
org = (flew.groupby("ORIGIN", observed=True)["ARR_DEL15"]
       .agg(["mean", "count"]))
top_vol = org.nlargest(20, "count")
stats["top_origin_airports_by_volume"] = {
    str(k): {"delay_rate": round(float(r["mean"]), 4), "flights": int(r["count"])}
    for k, r in top_vol.iterrows()}
org_big = org[org["count"] >= 5000].sort_values("mean", ascending=False)
stats["worst_origin_airports_5000plus"] = {
    str(k): {"delay_rate": round(float(r["mean"]), 4), "flights": int(r["count"])}
    for k, r in org_big.head(15).iterrows()}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
s = top_vol.sort_values("mean", ascending=False)
sns.barplot(x=s["mean"] * 100, y=[str(i) for i in s.index],
            hue=[str(i) for i in s.index], legend=False, ax=axes[0], palette="viridis")
axes[0].set_title("Delay rate: 20 busiest origin airports")
axes[0].set_xlabel("Delayed flights (%)")
axes[0].set_ylabel("Origin airport")
s2 = org_big.head(15).sort_values("mean")
sns.barplot(x=s2["mean"] * 100, y=[str(i) for i in s2.index],
            hue=[str(i) for i in s2.index], legend=False, ax=axes[1], palette="magma")
axes[1].set_title("Delay rate: 15 worst airports (>= 5000 flights)")
axes[1].set_xlabel("Delayed flights (%)")
axes[1].set_ylabel("Origin airport")
fig.tight_layout()
fig.savefig("reports/figures/fig03_delay_by_airport.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. month
mon = (flew.groupby(["YEAR", "MONTH"])["ARR_DEL15"].agg(["mean", "count"])
       .reset_index())
mon["label"] = mon["YEAR"].astype(str) + "-" + mon["MONTH"].map({1: "Jan", 2: "Feb", 3: "Mar"})
stats["by_month"] = mon[["label", "mean", "count"]].assign(
    mean=lambda x: x["mean"].round(4)).to_dict(orient="records")
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=mon, x="label", y=mon["mean"] * 100, hue="label", legend=False, ax=ax, palette="crest")
for i, r in mon.iterrows():
    ax.text(i, r["mean"] * 100 + 0.2, f"{r['mean']*100:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("Delayed flights (%)")
ax.set_xlabel("Year-month")
ax.set_title("Arrival delay rate by month and year")
fig.tight_layout()
fig.savefig("reports/figures/fig04_delay_by_month.png")
plt.close(fig)

# ---------------------------------------------------------------- 5. day / week
dow = flew.groupby("DAY_OF_WEEK")["ARR_DEL15"].agg(["mean", "count"])
dom = flew.groupby("DAY_OF_MONTH")["ARR_DEL15"].agg(["mean", "count"])
stats["by_day_of_week"] = {int(k): round(float(v), 4) for k, v in dow["mean"].items()}
stats["by_day_of_month"] = {int(k): round(float(v), 4) for k, v in dom["mean"].items()}
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].bar(names, dow["mean"] * 100, color="#4c72b0")
axes[0].set_title("Delay rate by day of week")
axes[0].set_ylabel("Delayed flights (%)")
axes[0].set_ylim(0, dow["mean"].max() * 115)
axes[1].plot(dom.index, dom["mean"] * 100, marker="o", ms=4)
axes[1].set_title("Delay rate by day of month")
axes[1].set_xlabel("Day of month")
axes[1].set_ylabel("Delayed flights (%)")
axes[1].set_xticks(range(1, 32, 2))
fig.tight_layout()
fig.savefig("reports/figures/fig05_delay_by_day.png")
plt.close(fig)

# ---------------------------------------------------------------- 6. time block
blk = (flew.groupby(["DEP_HOUR", "DEP_TIME_BLK"], observed=True)["ARR_DEL15"]
       .agg(["mean", "count"]).reset_index().sort_values("DEP_HOUR"))
stats["by_dep_block"] = [
    {"block": str(r["DEP_TIME_BLK"]), "hour": int(r["DEP_HOUR"]),
     "delay_rate": round(float(r["mean"]), 4), "flights": int(r["count"])}
    for _, r in blk.iterrows()]
fig, ax = plt.subplots(figsize=(12, 4.5))
sns.lineplot(data=blk, x=blk["DEP_TIME_BLK"].astype(str), y=blk["mean"] * 100,
             marker="o", ax=ax)
ax.tick_params(axis="x", labelrotation=45, labelsize=8)
for lbl in ax.get_xticklabels():
    lbl.set_ha("right")
ax.set_ylabel("Delayed flights (%)")
ax.set_xlabel("Scheduled departure time block")
ax.set_title("Arrival delay rate by scheduled departure time of day")
fig.tight_layout()
fig.savefig("reports/figures/fig06_delay_by_timeblock.png")
plt.close(fig)

# ---------------------------------------------------------------- 7. dep vs arr
ct = pd.crosstab(flew["DEP_DEL15"], flew["ARR_DEL15"], normalize=True) * 100
stats["dep_vs_arr_pct"] = {f"dep={k[0]},arr={k[1]}": round(float(v), 2)
                                for k, v in ct.stack().items()}
stats["dep_delay_rate"] = round(float(flew["DEP_DEL15"].mean()), 4)
stats["arr_delay_rate"] = round(float(flew["ARR_DEL15"].mean()), 4)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ct_abs = pd.crosstab(flew["DEP_DEL15"], flew["ARR_DEL15"]).astype(float)
sns.heatmap(ct_abs, annot=True, fmt=",", cmap="Blues", ax=axes[0])
axes[0].set_title("Departure delay (rows) vs arrival delay (cols)")
axes[0].set_xlabel("ARR_DEL15")
axes[0].set_ylabel("DEP_DEL15")
rat = flew.groupby("DEP_HOUR")[["DEP_DEL15", "ARR_DEL15"]].mean() * 100
rat.plot(ax=axes[1], marker="o")
axes[1].set_xlabel("Scheduled departure hour")
axes[1].set_ylabel("Delayed flights (%)")
axes[1].set_title("Departure vs arrival delay rate by hour")
fig.tight_layout()
fig.savefig("reports/figures/fig07_dep_vs_arr_delay.png")
plt.close(fig)

# ---------------------------------------------------------------- 8. distance
bins = [0, 250, 500, 750, 1000, 1500, 2000, 6000]
labels = ["<=250", "251-500", "501-750", "751-1000", "1001-1500", "1501-2000", ">2000"]
flew["DIST_BIN"] = pd.cut(flew["DISTANCE"], bins=bins, labels=labels)
dist = flew.groupby("DIST_BIN", observed=False)["ARR_DEL15"].agg(["mean", "count"])
stats["by_distance_bin"] = {str(k): {"delay_rate": round(float(r["mean"]), 4),
                                     "flights": int(r["count"])}
                           for k, r in dist.iterrows()}
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(dist.index.astype(str), dist["mean"] * 100, color="#55a868")
for i, r in enumerate(dist["mean"]):
    ax.text(i, r * 100 + 0.2, f"{r*100:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("Delayed flights (%)")
ax.set_xlabel("Distance (miles)")
ax.set_title("Arrival delay rate by flight distance")
fig.tight_layout()
fig.savefig("reports/figures/fig08_delay_by_distance.png")
plt.close(fig)

# ---------------------------------------------------------------- 9. cancelled
allf = df
cm = (allf.groupby(["YEAR", "MONTH"])
      .agg(cancel_rate=("CANCELLED", "mean"),
           divert_rate=("DIVERTED", "mean"),
           flights=("YEAR", "size")).reset_index())
cm["label"] = cm["YEAR"].astype(str) + "-" + cm["MONTH"].map({1: "Jan", 2: "Feb", 3: "Mar"})
stats["cancel_divert_by_month"] = cm.assign(
    cancel_rate=lambda x: x["cancel_rate"].round(4),
    divert_rate=lambda x: x["divert_rate"].round(4))[
    ["label", "cancel_rate", "divert_rate", "flights"]].to_dict(orient="records")
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(cm))
ax.bar(x - 0.2, cm["cancel_rate"] * 100, width=0.4, label="Cancelled")
ax.bar(x + 0.2, cm["divert_rate"] * 100, width=0.4, label="Diverted")
ax.set_xticks(x, cm["label"])
ax.set_ylabel("Flights (%)")
ax.set_title("Cancelled and diverted flights by month")
ax.legend()
fig.tight_layout()
fig.savefig("reports/figures/fig09_cancelled_diverted_by_month.png")
plt.close(fig)

# ---------------------------------------------------------------- 10. heatmap
hm = (flew.groupby(["OP_UNIQUE_CARRIER", "YEAR", "MONTH"], observed=True)["ARR_DEL15"]
      .mean().reset_index())
hm["col"] = hm["YEAR"].astype(str) + "-" + hm["MONTH"].map({1: "Jan", 2: "Feb", 3: "Mar"})
piv = hm.pivot(index="OP_UNIQUE_CARRIER", columns="col", values="ARR_DEL15").astype(float) * 100
piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Delayed (%)"})
ax.set_title("Delay rate (%) by airline and month")
ax.set_xlabel("")
ax.set_ylabel("Carrier code")
fig.tight_layout()
fig.savefig("reports/figures/fig10_airline_month_heatmap.png")
plt.close(fig)

# ---------------------------------------------------------------- 11. hour-month
hm2 = (flew.groupby(["DEP_HOUR", "YEAR", "MONTH"])["ARR_DEL15"].mean().reset_index())
hm2["col"] = hm2["YEAR"].astype(str) + "-" + hm2["MONTH"].map({1: "Jan", 2: "Feb", 3: "Mar"})
piv2 = hm2.pivot(index="DEP_HOUR", columns="col", values="ARR_DEL15").astype(float) * 100
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(piv2, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Delayed (%)"})
ax.set_title("Delay rate (%) by departure hour and month")
ax.set_ylabel("Scheduled departure hour")
ax.set_xlabel("")
fig.tight_layout()
fig.savefig("reports/figures/fig11_hour_month_heatmap.png")
plt.close(fig)

with open("reports/eda_stats.json", "w") as f:
    json.dump(stats, f, indent=2, default=lambda o: str(o))

print(json.dumps({k: v for k, v in stats.items() if k not in (
    "by_airport_dummy",)}, indent=2, default=str)[:6000])
print("\nfigures:", sorted(os.listdir("reports/figures")))
