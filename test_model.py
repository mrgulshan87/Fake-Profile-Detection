from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
bundle = joblib.load(BASE_DIR / "model" / "fake_profile_model.joblib")
metrics = joblib.load(BASE_DIR / "model" / "metrics.joblib")

print(f"Hold-out accuracy : {metrics['accuracy']:.2%}")
print(f"Hold-out ROC-AUC  : {metrics['roc_auc']:.4f}")
print("\nConfusion matrix [Fake, Genuine]:")
for row in metrics["confusion_matrix"]:
    print(row)

# Verify that one genuine and one fake record from the supplied dataset
# can be transformed using exactly the same feature engineering as training.
from train_model import build_features

for filename, expected in [("users.csv", "Genuine"), ("fusers.csv", "Fake")]:
    df = pd.read_csv(BASE_DIR / "data" / "srm csv" / filename)
    row = df.iloc[[0]]
    features = build_features(row)
    pred = int(bundle["model"].predict(features)[0])
    probability = bundle["model"].predict_proba(features)[0]
    label = "Genuine" if pred == 1 else "Fake"
    print(
        f"{filename} first record -> {label} (expected {expected}); "
        f"confidence={max(probability) * 100:.1f}%"
    )
