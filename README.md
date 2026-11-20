# Customer Churn Predictor

A Machine Learning web application that predicts whether a customer is likely to churn (leave) based on their usage metrics. Built with a Python Flask backend, a trained Random Forest classifier, and a clean minimal frontend.

---

## Project Structure

```
costumer_project/
│
├── app.py                                      # Flask backend server
├── train_model.py                              # Model training script
├── model.joblib                                # Serialized trained ML model
├── scaler.joblib                               # Serialized StandardScaler
├── requirements.txt                            # Python dependencies
├── vercel.json                                 # Vercel deployment config
├── customer_churn_dataset-testing-master.csv   # Dataset (64,374 rows)
│
├── templates/
│   └── index.html                              # Web UI
│
├── static/
│   ├── style.css                               # Styling
│   └── app.js                                  # Frontend logic
│
├── churn_analysis.ipynb                        # Full ML pipeline notebook
└── churn_simple_analysis.ipynb                 # Beginner-friendly notebook
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3, Flask |
| Machine Learning | scikit-learn (Random Forest, Logistic Regression) |
| Data Processing | pandas, NumPy |
| Model Serialization | joblib |
| Frontend | HTML5, CSS3 (Vanilla), JavaScript (Vanilla) |
| Fonts | Google Fonts — Outfit |
| Notebook | Jupyter Notebook (.ipynb) |
| Deployment | Vercel |

---

## How It Works

### 1. Dataset
The dataset (`customer_churn_dataset-testing-master.csv`) contains **64,374 customer records** with 12 columns:

| Column | Type | Description |
|---|---|---|
| CustomerID | Identifier | Dropped during training |
| Age | Numeric | Customer age |
| Gender | Categorical | Male / Female |
| Tenure | Numeric | Months as a customer |
| Usage Frequency | Numeric | Service uses per month |
| Support Calls | Numeric | Support calls made |
| Payment Delay | Numeric | Average payment delay in days |
| Subscription Type | Categorical | Basic / Standard / Premium |
| Contract Length | Categorical | Monthly / Quarterly / Annual |
| Total Spend | Numeric | Total amount spent ($) |
| Last Interaction | Numeric | Days since last interaction |
| **Churn** | **Target** | **0 = Stayed, 1 = Churned** |

### 2. Machine Learning Pipeline

1. **Data Cleaning**: `CustomerID` is dropped as it has no predictive value.
2. **Encoding**: Categorical columns are mapped to integers:
   - `Gender`: Female → 0, Male → 1
   - `Subscription Type`: Basic → 0, Standard → 1, Premium → 2
   - `Contract Length`: Monthly → 0, Quarterly → 1, Annual → 2
3. **Train/Test Split**: 80% training, 20% testing (stratified).
4. **Feature Scaling**: `StandardScaler` is applied to numerical columns so all features are on an equal scale.
5. **Model Training**: Two models are trained and compared:

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 82.55% | 0.9023 |
| **Random Forest** ✅ | **99.91%** | **0.9999** |

6. **Serialization**: The best model (`model.joblib`) and the scaler (`scaler.joblib`) are saved and loaded by the Flask app at runtime.

### 3. Flask Web Application

- `app.py` loads the saved model and scaler on startup.
- The `/predict` endpoint accepts a `POST` request with customer data as JSON, preprocesses the input using the same mappings and scaler from training, and returns:
  ```json
  {
    "status": "success",
    "churn_prediction": 1,
    "churn_probability": 74.5,
    "risk_level": "High"
  }
  ```
- The frontend (`app.js`) sends the form data as a JSON payload to `/predict` and dynamically updates the UI with the result — no page reload needed.

### 4. Web Interface
- **Left Panel**: Input form for all 10 customer features (numeric inputs + dropdowns).
- **Right Panel**: Displays the result with a circular probability gauge, a color-coded risk badge (🟢 Low / 🔴 High), and a recommended retention action.

---

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (only needed once)
python train_model.py

# 3. Start the Flask server
python app.py

# 4. Open in browser
# http://127.0.0.1:5000
```

---

## Deploying to Vercel

```bash
# Install Vercel CLI
npm install -g vercel

# Deploy from project root
vercel
```

Vercel automatically detects `vercel.json` and uses the `@vercel/python` builder to run the Flask app as a serverless function.

---

## Jupyter Notebooks

| Notebook | Description |
|---|---|
| `churn_analysis.ipynb` | Full pipeline: EDA, visualizations, model comparison, ROC curves, feature importance |
| `churn_simple_analysis.ipynb` | Beginner-friendly: clean steps, Logistic Regression & Decision Tree only |
