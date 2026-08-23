from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "srm csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

# Feature set follows the project's proposed-system description and the
# original college UI pattern: profile picture, username/name signals,
# description, URL/privacy, and account activity.
FEATURES = [
    "profile_pic",
    "username_length",
    "fullname_words",
    "fullname_length",
    "name_equals_username",
    "description_length",
    "external_url",
    "private",
    "statuses_count",
    "followers_count",
    "friends_count",
]


def _has_profile_picture(row):
    value = row.get("profile_image_url")
    default_image = row.get("default_profile_image")
    if pd.notna(default_image) and str(default_image).strip().lower() in {"1", "true", "yes"}:
        return 0
    return int(pd.notna(value) and str(value).strip() != "")


def build_features(df):
    out = pd.DataFrame(index=df.index)
    name = df["name"].fillna("").astype(str).str.strip()
    username = df["screen_name"].fillna("").astype(str).str.strip()
    description = df["description"].fillna("").astype(str)

    out["profile_pic"] = df.apply(_has_profile_picture, axis=1).astype(int)
    out["username_length"] = username.str.len().astype(int)
    out["fullname_words"] = name.str.split().str.len().astype(int)
    out["fullname_length"] = name.str.len().astype(int)
    out["name_equals_username"] = (
        name.str.replace(r"\s+", "", regex=True).str.lower()
        == username.str.lower()
    ).astype(int)
    out["description_length"] = description.str.len().astype(int)
    out["external_url"] = df["url"].fillna("").astype(str).str.strip().ne("").astype(int)
    out["private"] = df["protected"].fillna(0).astype(str).str.lower().isin(["1", "1.0", "true", "yes"]).astype(int)

    for col in ["statuses_count", "followers_count", "friends_count"]:
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    return out[FEATURES]


def load_data():
    genuine = pd.read_csv(DATA_DIR / "users.csv")
    fake = pd.read_csv(DATA_DIR / "fusers.csv")
    x = pd.concat([genuine, fake], ignore_index=True)
    y = np.r_[np.ones(len(genuine), dtype=int), np.zeros(len(fake), dtype=int)]
    return build_features(x), y


def train():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=44, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        oob_score=True,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(
            y_test, pred, target_names=["Fake", "Genuine"], output_dict=True
        ),
    }

    joblib.dump(
        {"model": model, "features": FEATURES},
        MODEL_DIR / "fake_profile_model.joblib",
    )
    joblib.dump(metrics, MODEL_DIR / "metrics.joblib")
    return metrics


if __name__ == "__main__":
    metrics = train()
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"ROC-AUC:  {metrics['roc_auc']:.4f}")
