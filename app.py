from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "fake_profile_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.joblib"

app = Flask(__name__)


def load_artifacts():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        from train_model import train
        train()
    return joblib.load(MODEL_PATH), joblib.load(METRICS_PATH)


ARTIFACTS, METRICS = load_artifacts()
MODEL = ARTIFACTS["model"]
FEATURES = ARTIFACTS["features"]


def parse_int(value, field):
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a non-negative number.")


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    values = {
        "profile_pic": "1",
        "username": "",
        "fullname": "",
        "description": "",
        "external_url": "0",
        "private": "0",
        "statuses_count": "0",
        "followers_count": "0",
        "friends_count": "0",
    }

    if request.method == "POST":
        try:
            for key in values:
                values[key] = request.form.get(key, values[key])

            username = str(values["username"]).strip()
            fullname = str(values["fullname"]).strip()
            description = str(values["description"]).strip()
            if not username:
                raise ValueError("Username is required.")
            if not fullname:
                raise ValueError("Full name is required.")

            row = {
                "profile_pic": int(values["profile_pic"]),
                "username_length": len(username),
                "fullname_words": len(fullname.split()),
                "fullname_length": len(fullname),
                "name_equals_username": int(
                    fullname.replace(" ", "").lower() == username.lower()
                ),
                "description_length": len(description),
                "external_url": int(values["external_url"]),
                "private": int(values["private"]),
                "statuses_count": parse_int(values["statuses_count"], "Posts"),
                "followers_count": parse_int(values["followers_count"], "Followers"),
                "friends_count": parse_int(values["friends_count"], "Following"),
            }

            X = pd.DataFrame([row])[FEATURES]
            prediction = int(MODEL.predict(X)[0])
            probability = MODEL.predict_proba(X)[0]
            fake_probability = float(probability[0])
            genuine_probability = float(probability[1])

            result = {
                "label": "GENUINE" if prediction == 1 else "FAKE",
                "is_genuine": prediction == 1,
                "confidence": max(fake_probability, genuine_probability) * 100,
                "fake_probability": fake_probability * 100,
                "genuine_probability": genuine_probability * 100,
            }
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        result=result,
        error=error,
        values=values,
        accuracy=METRICS["accuracy"] * 100,
        roc_auc=METRICS["roc_auc"],
    )


if __name__ == "__main__":
    app.run(debug=True)
