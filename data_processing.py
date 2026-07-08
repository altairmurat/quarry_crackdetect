import pandas as pd
import numpy as np
import zipfile

ZIP_FILE = "Data.zip"

# =====================================================
# LOAD FILES
# =====================================================

with zipfile.ZipFile(ZIP_FILE) as z:

    movement = pd.read_csv(
        z.open(
            "radar-deformation-data/West Wall Prism Movements - 3 months to 20-Feb-14.csv"
        )
    )

    rain2013 = pd.read_csv(
        z.open(
            "weather-data/IDCJAC0009_029167_2013_Data.csv"
        )
    )

    rain2014 = pd.read_csv(
        z.open(
            "weather-data/IDCJAC0009_029167_2014_Data.csv"
        )
    )

    blasts = pd.read_csv(
        z.open(
            "seismic-event-data/events-and-blasts.csv"
        )
    )

# =====================================================
# DATETIME
# =====================================================

movement["datetime"] = pd.to_datetime(
    movement["Date"] + " " + movement["Time"],
    format="%d-%b-%y %H:%M:%S",
    errors="coerce"
)

movement["displacement"] = (
    movement["Cumulative 3D Movement (mm) Since 20th Nov"]
)

movement = movement[
    ["datetime", "displacement"]
].copy()

movement = movement.dropna()

movement = movement.sort_values("datetime")

# =====================================================
# REMOVE DUPLICATE TIMESTAMPS
# =====================================================

movement = (
    movement
    .groupby("datetime", as_index=False)
    .agg({
        "displacement": "mean"
    })
)

print("Rows after grouping:", len(movement))

# =====================================================
# TIME DIFFERENCE
# =====================================================

dt_hours = (
    movement["datetime"]
    .diff()
    .dt.total_seconds()
    / 3600
)

dt_hours = dt_hours.replace(0, np.nan)

# =====================================================
# VELOCITY
# =====================================================

movement["velocity"] = (
    movement["displacement"]
    .diff()
    / dt_hours
)

# =====================================================
# ACCELERATION
# =====================================================

movement["acceleration_of_displacement"] = (
    movement["velocity"]
    .diff()
    / dt_hours
)

# =====================================================
# SMOOTHING
# =====================================================

movement["velocity"] = (
    movement["velocity"]
    .rolling(3, min_periods=1)
    .mean()
)

movement["acceleration_of_displacement"] = (
    movement["acceleration_of_displacement"]
    .rolling(3, min_periods=1)
    .mean()
)

# =====================================================
# RAINFALL
# =====================================================

rain = pd.concat(
    [rain2013, rain2014],
    ignore_index=True
)

rain["date"] = pd.to_datetime(
    dict(
        year=rain["Year"],
        month=rain["Month"],
        day=rain["Day"]
    )
)

rain = rain.rename(
    columns={
        "Rainfall amount (millimetres)": "rainfall"
    }
)

movement["date"] = (
    movement["datetime"]
    .dt.floor("D")
)

movement = movement.merge(
    rain[["date", "rainfall"]],
    on="date",
    how="left"
)

movement["rainfall"] = (
    movement["rainfall"]
    .fillna(0)
)

# =====================================================
# BLAST EVENTS
# =====================================================

blasts["blast_time"] = pd.to_datetime(
    blasts["EventTimeEpochSeconds"],
    unit="s"
)

movement["blast_event"] = 0
movement["time_since_blast"] = 999999

for idx, row in movement.iterrows():

    prev = blasts[
        blasts["blast_time"] <= row["datetime"]
    ]

    if len(prev) == 0:
        continue

    last_blast = prev["blast_time"].max()

    hours = (
        row["datetime"] - last_blast
    ).total_seconds() / 3600

    movement.loc[idx, "time_since_blast"] = hours

    if hours <= 24:
        movement.loc[idx, "blast_event"] = 1

# =====================================================
# CLEAN
# =====================================================

movement.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

movement.dropna(
    subset=[
        "velocity",
        "acceleration_of_displacement"
    ],
    inplace=True
)

# =====================================================
# CREATE RISK SCORE
# =====================================================

risk = (
      0.40 * movement["displacement"].rank(pct=True)
    + 0.30 * movement["velocity"].rank(pct=True)
    + 0.20 * movement["acceleration_of_displacement"].rank(pct=True)
    + 0.10 * movement["rainfall"].rank(pct=True)
)

movement["risk_score"] = risk

# =====================================================
# FUTURE RISK
# =====================================================

LOOKAHEAD = 10

movement["future_risk"] = (
    movement["risk_score"]
    .shift(-LOOKAHEAD)
)

movement.dropna(
    subset=["future_risk"],
    inplace=True
)

# =====================================================
# FUTURE DAMAGE LABEL
# =====================================================

q1 = movement["future_risk"].quantile(0.25)
q2 = movement["future_risk"].quantile(0.50)
q3 = movement["future_risk"].quantile(0.75)

def classify(x):

    if x < q1:
        return "healthy"

    elif x < q2:
        return "warning"

    elif x < q3:
        return "danger"

    else:
        return "critical"

movement["damage_level"] = (
    movement["future_risk"]
    .apply(classify)
)

# =====================================================
# FINAL DATASET
# =====================================================

final_df = movement[
    [
        "displacement",
        "velocity",
        "acceleration_of_displacement",
        "rainfall",
        "blast_event",
        "time_since_blast",
        "damage_level"
    ]
]

final_df.to_csv(
    "landslide_ml_dataset_labeled.csv",
    index=False
)

print("\nRows:", len(final_df))
print("\nClass distribution:")
print(
    final_df["damage_level"]
    .value_counts()
)

print("\nSaved:")
print("landslide_ml_dataset_labeled.csv")