# 🕵️ Fake Profile Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Flask](https://img.shields.io/badge/Flask-black)
![scikit--learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange)

An ML-powered web app that classifies social media profiles as genuine or fake
using a Random Forest classifier, trained on engineered profile-level signals.
This is the updated, runnable version of the original college mini project
**Fake Profile Detection on Social Networking Websites**.

## ✨ What was fixed and improved

- Replaced obsolete Python / old scikit-learn code with current, compatible code
- Removed Google Colab-only commands from the runnable application
- Added a Flask web interface with an Instagram-style profile-analysis layout
- Added automatic feature calculation (username, full-name , name matching)
- Added profile-picture, external-URL, and private-account signals
- Kept the Random Forest classifier as the core ML algorithm
- Added a saved model + evaluation metrics
- Added `test_model.py` for quick dataset/model verification

## 🔎 Verification Inputs

The app evaluates 8 engineered numerical signals derived from these profile fields:

| # | Signal |
|---|--------|
| 1 | Profile picture availability |
| 2 | Username |
| 3 | Full name |
| 4 | Full-name |
| 5 | Bio / description  |
| 6 | External URL |
| 7 | Private account |
| 8 | Posts / followers / following |

## 🧱 Tech Stack

| Layer      | Technology                  |
|------------|-------------------------------|
| Backend    | Python, Flask                 |
| ML Model   | scikit-learn (Random Forest)  |
| Notebooks  | Kmeans, Neural Network, SVM, Random Forest comparisons |
| Frontend   | HTML, CSS (Instagram-style profile layout) |

## 📂 Project Structure

```
├── app.py                       # Flask web app
├── train_model.py               # Trains & saves the Random Forest model
├── test_model.py                # Quick verification on hold-out data
├── model/                       # Saved model + metrics (.joblib)
├── data/srm csv/                # Training dataset
├── templates/, static/          # Web UI
├── *.ipynb                      # Exploratory notebooks (KMeans, Neural Net, SVM, Random Forest)
└── pdf/                         # Project report
```

## 🚀 Run in VS Code

### 1. Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
```

### 2. Install packages
```bash
pip install -r requirements.txt
```

### 3. Start the website
```bash
python app.py
```
Open **http://127.0.0.1:5000**

### 4. Run model verification
```bash
python test_model.py
```
Prints hold-out accuracy/ROC-AUC and predictions for one genuine and one fake sample record.

## 🔁 Retrain the Model
```bash
python train_model.py
```
Updates `model/fake_profile_model.joblib` and `model/metrics.joblib`.

## 📸 Screenshot

![App Screenshot](Screenshot.png)

## ⚠️ Important Academic Note

The project report describes a Random Forest approach using profile-level
signals (profile picture, username/name properties, external URL, privacy, posts, followers, following). This app follows that
flow and produces an ML classification based on the supplied academic
dataset — **it is not proof that a real-world social media account is
fraudulent**, and should not be used as one.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 👤 Author

**Gulshan Kumar Kushwaha**
[GitHub](https://github.com/mrgulshan87) · [LinkedIn](https://linkedin.com/in/gulshan-kumar-kushwaha-b62282214)
