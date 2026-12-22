"""Step 1 - Combine the six CSVs, validate them and save cleaned data.

Outputs:
  data/clean/flights_combined.parquet   all flights (cancelled/diverted kept, flagged)
  data/clean/flights_completed.parquet  flights that actually flew (model base)
  reports/validation.json               all validation numbers
"""

import glob
import json
import os

import numpy as np
import pandas as pd

os.makedirs("data/clean", exist_ok=True)
os.makedirs("reports", exist_ok=True)

MONTH_NUM = {"Jan": 1, "Feb": 2, "March": 3}
report = {}

# ---------------------------------------------------------------- load
frames = []
for f in sorted(glob.glob("data/*_ontime.csv")):
    part = os.path.basename(f).split("_")  # e.g. Jan_2019_ontime.csv
    df = pd.read_csv(f, low_memory=False)
    df["YEAR"] = int(part[1])
    df["MONTH"] = MONTH_NUM[part[0]]
    frames.append(df)
df = pd.concat(frames, ignore_index=True)
report["rows_raw"] = int(len(df))
report["raw_columns"] = [c for c in df.columns if not str(c).startswith("Unnamed")]

# ---------------------------------------------------------------- clean
# The source files end with a comma, which creates one empty column.
df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])

# Exact duplicate rows (same year and month included).
dups_full = int(df.duplicated().sum())
df = df.drop_duplicates(keep="first").reset_index(drop=True)
report["exact_duplicates_removed"] = dups_full

# Duplicates on everything except the actual clock times
# (same carrier, flight number, date, route, block). These are flagged,
# not removed: they can be real extra flights in the same block.
key = [c for c in df.columns if c not in ("DEP_TIME", "ARR_TIME")]
dup_key = df.duplicated(subset=key, keep=False)
report["near_duplicate_rows_flagged"] = int(dup_key.sum())

# ---------------------------------------------------------------- types
cols = [
    "YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
    "OP_UNIQUE_CARRIER", "OP_CARRIER_AIRLINE_ID", "OP_CARRIER", "TAIL_NUM",
    "OP_CARRIER_FL_NUM",
    "ORIGIN_AIRPORT_ID", "ORIGIN_AIRPORT_SEQ_ID", "ORIGIN",
    "DEST_AIRPORT_ID", "DEST_AIRPORT_SEQ_ID", "DEST",
    "DEP_TIME", "DEP_DEL15", "DEP_TIME_BLK",
    "ARR_TIME", "ARR_DEL15",
    "CANCELLED", "DIVERTED", "DISTANCE",
]
df = df[cols]
for c in ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
          "OP_CARRIER_AIRLINE_ID", "ORIGIN_AIRPORT_ID", "ORIGIN_AIRPORT_SEQ_ID",
          "DEST_AIRPORT_ID", "DEST_AIRPORT_SEQ_ID"]:
    df[c] = df[c].astype("int32")
df["OP_CARRIER_FL_NUM"] = df["OP_CARRIER_FL_NUM"].astype("int16")
df["DISTANCE"] = df["DISTANCE"].astype("int16")
for c in ["OP_UNIQUE_CARRIER", "OP_CARRIER", "ORIGIN", "DEST", "DEP_TIME_BLK"]:
    df[c] = df[c].astype("category")

# ---------------------------------------------------------------- validation
issues = {}
issues["nulls_raw"] = {c: int(n) for c, n in df.isna().sum().items()}

# Invalid HHMM clock values (minutes part must be 0-59, max 2400).
def bad_clock(s):
    s = s.dropna().astype(int)
    return int(((s % 100) > 59).sum() + (s > 2400).sum())

issues["invalid_dep_time"] = bad_clock(df["DEP_TIME"])
issues["invalid_arr_time"] = bad_clock(df["ARR_TIME"])

# Calendar check: day of month must be valid for the month/year,
# and DAY_OF_WEEK must match the real weekday (1=Monday).
dates = pd.to_datetime(
    dict(year=df["YEAR"], month=df["MONTH"], day=df["DAY_OF_MONTH"]),
    errors="coerce",
)
issues["invalid_calendar_dates"] = int(dates.isna().sum())
issues["day_of_week_mismatch"] = int(
    (dates.dt.dayofweek + 1 != df["DAY_OF_WEEK"]).fillna(False).sum()
)
issues["bad_distance"] = int((df["DISTANCE"] <= 0).sum())
issues["same_origin_dest"] = int((df["ORIGIN"] == df["DEST"]).sum())

# Flags must be 0/1 only.
issues["flag_values"] = {
    c: sorted(df[c].dropna().unique().tolist())
    for c in ["CANCELLED", "DIVERTED", "DEP_DEL15", "ARR_DEL15"]
}

# Cancelled and diverted rows must not have actual times.
flew = (df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)
issues["cancelled_but_has_dep_time"] = int(((df["CANCELLED"] == 1) & df["DEP_TIME"].notna()).sum())
issues["diverted_but_has_arr_time"] = int(((df["DIVERTED"] == 1) & df["ARR_TIME"].notna()).sum())
issues["flew_but_missing_dep_time"] = int((flew & df["DEP_TIME"].isna()).sum())
issues["flew_but_missing_arr_time"] = int((flew & df["ARR_TIME"].isna()).sum())

# ---------------------------------------------------------------- flags / NA
# Cancelled or diverted flights never departed or arrived. Their times and
# delay labels must be missing, not 0.
not_flown = ~flew
for c in ["DEP_TIME", "ARR_TIME", "DEP_DEL15", "ARR_DEL15"]:
    df.loc[not_flown, c] = np.nan

for c in ["DEP_TIME", "ARR_TIME"]:
    df[c] = df[c].round().astype("Int16")
for c in ["DEP_DEL15", "ARR_DEL15", "CANCELLED", "DIVERTED"]:
    df[c] = df[c].round().astype("Int8")

# Time block -> scheduled hour (0-23) for EDA and modelling.
df["DEP_HOUR"] = df["DEP_TIME_BLK"].astype(str).str.slice(0, 2).astype("int8")
df["ROUTE"] = (df["ORIGIN"].astype(str) + "-" + df["DEST"].astype(str)).astype("category")

# ---------------------------------------------------------------- reports
report["nulls_cleaned"] = {c: int(n) for c, n in df.isna().sum().items()}
report["validation_issues"] = issues
report["cancelled_rows"] = int(df["CANCELLED"].sum())
report["diverted_rows"] = int(df["DIVERTED"].sum())
report["flew_rows"] = int(flew.sum())
report["target_delayed_rows"] = int(df["ARR_DEL15"].sum())
report["target_delay_rate"] = round(float(df["ARR_DEL15"].mean()), 4)
report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
report["rows_by_month"] = (
    df.groupby(["YEAR", "MONTH"]).size().reset_index(name="rows")
    .to_dict(orient="records")
)

df = df.sort_values(
    ["YEAR", "MONTH", "DAY_OF_MONTH", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM"],
    kind="stable",
).reset_index(drop=True)

all_path = "data/clean/flights_combined.parquet"
df.to_parquet(all_path, index=False, engine="pyarrow")

done = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].reset_index(drop=True)
done_path = "data/clean/flights_completed.parquet"
done.to_parquet(done_path, index=False, engine="pyarrow")
report["saved"] = {all_path: list(df.shape), done_path: list(done.shape)}

with open("reports/validation.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps({k: v for k, v in report.items()
                  if k not in ("dtypes", "nulls_raw", "nulls_cleaned")}, indent=2))
print("\nrows by month:\n", pd.DataFrame(report["rows_by_month"]).to_string(index=False))
print("\ndtypes:\n", df.dtypes.to_string())
