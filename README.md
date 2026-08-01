# Heart Disease Prediction — End-to-End ML Deployment

A complete machine-learning pipeline that predicts whether a patient is at risk of
heart disease from 13 clinical parameters, packaged as a Flask REST API and
deployed on Render.

**Assignment 10 — AI/ML · End-to-End Machine Learning Model Deployment using
GitHub and Render**

---

## 🚀 Live Demo

- **Deployed API:** _Add your Render URL here after deployment_  
  Example: `https://heart-disease-prediction.onrender.com`
- **Web UI:** `<render-url>/`
- **Health check:** `<render-url>/health`
- **Sample prediction (POST):** `<render-url>/predict`

---

## 📊 Dataset

- **Source:** [Kaggle — Heart Disease Dataset (johnsmith88)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- **Records:** 303 patients · 14 columns (13 features + 1 target)
- **Target distribution:** 165 (disease) · 138 (no disease) — well balanced
- **Missing values:** 0

| Feature     | Description                                       | Range      |
|-------------|---------------------------------------------------|------------|
| `age`       | Age in years                                      | 1 – 120    |
| `sex`       | 0 = female, 1 = male                              | 0 – 1      |
| `cp`        | Chest-pain type                                   | 0 – 3      |
| `trestbps`  | Resting blood pressure (mm Hg)                    | 50 – 250   |
| `chol`      | Serum cholesterol (mg/dl)                         | 100 – 600  |
| `fbs`       | Fasting blood sugar > 120 mg/dl                   | 0 – 1      |
| `restecg`   | Resting ECG result                                | 0 – 2      |
| `thalach`   | Maximum heart rate achieved                       | 60 – 230   |
| `exang`     | Exercise-induced angina                           | 0 – 1      |
| `oldpeak`   | ST depression induced by exercise                 | 0.0 – 6.5  |
| `slope`     | Slope of peak exercise ST segment                 | 0 – 2      |
| `ca`        | # major vessels coloured by fluoroscopy           | 0 – 4      |
| `thal`      | Thalassemia                                       | 0 – 3      |
| `target`    | 1 = heart disease, 0 = no disease (label)         | 0 – 1      |

---

## 🧠 Model

- **Algorithm:** Logistic Regression (`scikit-learn`)
- **Preprocessing:** `StandardScaler` (zero mean, unit variance)
- **Train/test split:** 80 / 20 stratified
- **Test accuracy:** **80.33%**
- **Confusion matrix (test set, 61 patients):**

  |              | Pred. No Disease | Pred. Heart Disease |
  |--------------|------------------|---------------------|
  | **Actual No Disease**   | 19 | 9  |
  | **Actual Heart Disease**| 3  | 30 |

- **Classification report:**

  | Class | Precision | Recall | F1 |
  |-------|-----------|--------|-----|
  | No Disease | 0.86 | 0.68 | 0.76 |
  | Heart Disease | 0.77 | 0.91 | 0.83 |

- **Artefacts persisted with `joblib`:**
  - `model.pkl` — fitted Logistic Regression
  - `scaler.pkl` — fitted `StandardScaler`
  - `feature_names.pkl` — canonical feature order

---

## 🗂 Repository Structure

```
HeartDiseaseDeployment/
├── app.py                  # Flask REST API
├── train_model.py          # Training & evaluation script
├── model.pkl               # Trained model (joblib)
├── scaler.pkl              # Fitted StandardScaler
├── feature_names.pkl       # Feature-order reference
├── heart.csv               # Dataset
├── requirements.txt        # Pinned Python deps
├── Procfile                # Render / Heroku entry point
├── runtime.txt             # Python version pin
├── README.md               # This file
├── templates/
│   └── index.html          # Optional web UI
└── static/                 # (placeholder for assets)
```

---

## ⚙️ Run Locally

```bash
# 1. Clone
git clone https://github.com/<your-username>/HeartDiseaseDeployment.git
cd HeartDiseaseDeployment

# 2. (Recommended) create a virtual env
python -m venv .venv && source .venv/bin/activate

# 3. Install deps
pip install -r requirements.txt

# 4. (Optional) retrain the model
python train_model.py

# 5. Start the API
python app.py            # dev server
# or
gunicorn app:app         # production-style
```

The API will be available at `http://127.0.0.1:5000`.

---

## 🌐 API Reference

### `GET /`
HTML form for quick manual testing.

### `GET /health`
```json
{ "status": "ok", "model": "LogisticRegression", "features": [...] }
```

### `GET /features`
Returns the expected input schema (name, min, max, description).

### `POST /predict`
Accepts a JSON body of 13 patient features and returns the prediction.

**Request:**
```json
{
  "age": 57,
  "sex": 1,
  "cp": 0,
  "trestbps": 150,
  "chol": 276,
  "fbs": 0,
  "restecg": 0,
  "thalach": 112,
  "exang": 1,
  "oldpeak": 0.6,
  "slope": 1,
  "ca": 1,
  "thal": 1
}
```

**Response (200):**
```json
{
  "prediction": "Heart Disease Detected",
  "prediction_code": 1,
  "probability_heart_disease": 0.85,
  "probability_no_disease": 0.15
}
```

**Error responses:** `400` (missing / out-of-range / non-numeric features) and
`500` (model not loaded) — all return `{"error": "..."}`.

**Try with curl:**
```bash
curl -X POST https://<your-render-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"age":57,"sex":1,"cp":0,"trestbps":150,"chol":276,"fbs":0,"restecg":0,"thalach":112,"exang":1,"oldpeak":0.6,"slope":1,"ca":1,"thal":1}'
```

---

## ☁️ Deploy on Render

1. Push this folder to a **public GitHub repository**.
2. Go to [render.com](https://render.com) → **New +** → **Web Service**.
3. Connect the GitHub repo.
4. Render auto-detects Python. Configure:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT`
   - **Instance Type:** Free
5. Click **Create Web Service** and wait for the first build.
6. Copy the public URL (e.g. `https://heart-disease-prediction-xxxx.onrender.com`)
   and paste it at the top of this README.
7. Verify with `curl https://<your-url>/health`.

The included `Procfile` and `runtime.txt` make the Render configuration
zero-friction (the `Procfile` already supplies the start command).

---

## 📌 Conclusion (Task 5)

The Logistic Regression model achieved a test accuracy of **80.33%** with a
strong recall of **0.91** for the heart-disease class — clinically the most
important metric because missing a positive case is costlier than a false
alarm. The biggest deployment challenges were (1) ensuring the scaler and
feature order stayed in lockstep with the training pipeline, and (2) cold-start
latency on Render's free tier. Wrapping the model in a Flask service with
input validation turned an offline notebook into a production-grade API that
can be consumed by any front-end or downstream system. This assignment
reinforced the value of MLOps: versioned code, reproducible training,
serialised artefacts, container-friendly dependencies, and a single command
to ship — together they make the difference between an experiment and a
product.

---

## 🧪 Reproducing the Results

```bash
python train_model.py        # prints all Task 1 & Task 2 outputs
python app.py                # starts the API
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d @sample_patient.json
```

---

## 📜 License

For academic use (AI-ML Assignment 10).
