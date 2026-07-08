import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(
    "landslide_ml_dataset_clean.csv"
)

# =====================================================
# CLEAN
# =====================================================

df.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

df.dropna(inplace=True)

# =====================================================
# CREATE LAG FEATURES
# =====================================================

for lag in [1, 2, 3]:

    df[f"disp_lag_{lag}"] = (
        df["displacement"].shift(lag)
    )

    df[f"vel_lag_{lag}"] = (
        df["velocity"].shift(lag)
    )

    df[f"acc_lag_{lag}"] = (
        df["acceleration_of_displacement"]
        .shift(lag)
    )

# =====================================================
# REMOVE NEW NaNs FROM LAGS
# =====================================================

df.dropna(inplace=True)

# =====================================================
# NORMALIZED RISK SCORE
# =====================================================

velocity_rank = (
    df["velocity"]
    .rank(pct=True)
)

acc_rank = (
    df["acceleration_of_displacement"]
    .rank(pct=True)
)

rain_rank = (
    df["rainfall"]
    .rank(pct=True)
)

blast_rank = (
    df["blast_event"]
    .rank(pct=True)
)

risk_score = (

      0.60 * velocity_rank
    + 0.25 * acc_rank
    + 0.10 * rain_rank
    + 0.05 * blast_rank

)

df["risk_score"] = risk_score

# =====================================================
# DAMAGE LABELS
# =====================================================

q1 = df["risk_score"].quantile(0.25)
q2 = df["risk_score"].quantile(0.50)
q3 = df["risk_score"].quantile(0.75)

def classify(score):

    if score < q1:
        return "healthy"

    elif score < q2:
        return "warning"

    elif score < q3:
        return "danger"

    else:
        return "critical"

df["damage_level"] = (
    df["risk_score"]
    .apply(classify)
)

# =====================================================
# FEATURES
# =====================================================

feature_cols = [

    "displacement",
    "velocity",
    "acceleration_of_displacement",
    "rainfall",
    "blast_event",
    "time_since_blast",

    "disp_lag_1",
    "disp_lag_2",
    "disp_lag_3",

    "vel_lag_1",
    "vel_lag_2",
    "vel_lag_3",

    "acc_lag_1",
    "acc_lag_2",
    "acc_lag_3"
]

X = df[feature_cols]

y = df["damage_level"]

# =====================================================
# SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================================
# RANDOM FOREST
# =====================================================

model = RandomForestClassifier(
    n_estimators=1000,
    max_depth=15,
    min_samples_split=8,
    min_samples_leaf=3,
    class_weight="balanced",
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

# =====================================================
# TRAIN
# =====================================================

model.fit(
    X_train,
    y_train
)

# =====================================================
# PREDICT
# =====================================================

train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# =====================================================
# ACCURACY
# =====================================================

print("\n========== ACCURACY ==========")

print(
    "Train Accuracy :",
    round(
        accuracy_score(
            y_train,
            train_pred
        ),
        4
    )
)

print(
    "Test Accuracy  :",
    round(
        accuracy_score(
            y_test,
            test_pred
        ),
        4
    )
)

print(
    "OOB Accuracy   :",
    round(
        model.oob_score_,
        4
    )
)

# =====================================================
# REPORT
# =====================================================

print(
    "\n========== CLASSIFICATION REPORT ==========\n"
)

print(
    classification_report(
        y_test,
        test_pred
    )
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

print(
    "\n========== CONFUSION MATRIX ==========\n"
)

print(
    confusion_matrix(
        y_test,
        test_pred
    )
)

# =====================================================
# CROSS VALIDATION
# =====================================================

print(
    "\n========== 5-FOLD CROSS VALIDATION ==========\n"
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("Fold Scores:")
print(scores)

print(
    "\nMean CV Accuracy:",
    round(
        scores.mean(),
        4
    )
)

print(
    "Std CV Accuracy:",
    round(
        scores.std(),
        4
    )
)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame(
    {
        "Feature": feature_cols,
        "Importance":
            model.feature_importances_
    }
)

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(
    "\n========== FEATURE IMPORTANCE ==========\n"
)

print(importance)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(
    model,
    "damage_model.pkl"
)

print(
    "\nModel saved as damage_model.pkl"
)