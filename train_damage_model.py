
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load dataset
df = pd.read_csv("sensor_dataset_50_samples.csv")

X = df.drop(columns=["sample_id", "damage_level"])
y = df["damage_level"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)

print("\\n=== MODEL EVALUATION ===")
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print()
print(classification_report(y_test, pred))

# Save model
joblib.dump(model, "damage_model.pkl")
print("\\nSaved model as damage_model.pkl")

# Interactive testing
while True:
    ans = input("\\nTest your own sample? (y/n): ").strip().lower()
    if ans != "y":
        break

    row = {
        "accel_rms_g": float(input("accel_rms_g: ")),
        "dominant_freq_hz": float(input("dominant_freq_hz: ")),
        "strain_microstrain": float(input("strain_microstrain: ")),
        "tilt_deg": float(input("tilt_deg: ")),
        "temperature_c": float(input("temperature_c: ")),
        "humidity_pct": float(input("humidity_pct: ")),
        "displacement_mm": float(input("displacement_mm: "))
    }

    pred = model.predict(pd.DataFrame([row]))[0]
    probs = model.predict_proba(pd.DataFrame([row]))[0]

    print("\\nPrediction:", pred)
    print("Class probabilities:")
    for cls, p in zip(model.classes_, probs):
        print(f"  {cls}: {p:.3f}")
