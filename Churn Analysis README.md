# Telco Customer Churn Prediction & Retention Dashboard

An end-to-end Machine Learning pipeline and interactive **Streamlit** web application designed to predict telecom customer churn, explain key risk drivers, and recommend targeted retention actions.

Developed as an M.Tech Computer Science & Engineering project at **Inderprastha Engineering College (IPEC), Ghaziabad** (affiliated with Dr. A.P.J. Abdul Kalam Technical University, Lucknow).

---

## Project Overview

Subscription-based telecom operators face significant revenue loss from customer attrition. This project analyses the **IBM Telco Customer Churn** dataset (7,043 raw records; 7,032 after cleaning, with a 26.58% churn rate) using a strict, **zero-leakage** machine learning workflow:

1. **Data Audit & Cleaning:** Removed identifiers (`customerID`), coerced `TotalCharges` to numeric, dropped 11 blank zero-tenure rows, and consolidated redundant service labels.
2. **Leak-Free Preprocessing:** Applied drop-first One-Hot Encoding (23 features), performed a stratified 80/20 train-test split (`random_state=42`), fitted `StandardScaler` exclusively on the training set, and balanced only the training partition via random oversampling.
3. **Model Comparison:** Trained and evaluated **Logistic Regression**, **Random Forest**, and **Gradient Boosting** on the untouched 1,407-record hold-out test set.
4. **Interactive Deployment:** Exported the selected Random Forest model, scaler, and feature schema via `joblib` to power a real-time Streamlit dashboard.

---

## Model Performance (Hold-Out Test Set, $n = 1,407$)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7264 | 0.4909 | 0.7968 | 0.6075 | 0.8352 |
| **Random Forest (Selected)** | **0.7584** | **0.5318** | **0.7594** | **0.6256** | **0.8351** |
| Gradient Boosting | 0.7420 | 0.5099 | 0.7540 | 0.6084 | 0.8317 |

* **Selected Model:** **Random Forest** achieved the highest F1-Score (`0.6256`) and Accuracy (`0.7584`) while maintaining a strong ROC-AUC (`0.8351`), identifying 284 of 374 churners with fewer false positives than Logistic Regression.
* **Key Churn Drivers:** Month-to-month contracts (42.71% churn), electronic check payments (45.29% churn), fiber optic internet without security/tech support add-ons, and early customer tenure ($\le 6$ months).

---

## Dashboard Features

- **Live Risk Scoring:** Adjust customer demographics, contract terms, billing amounts, and add-on services to compute real-time churn probability and risk tier.
- **Retention Action Recommendations:** Generates tailored, data-backed retention strategies based on the active customer profile.
- **Threshold & Cohort Insights:** Explore historical churn distributions, model comparison metrics, and evaluation charts directly inside the app.

---

## Tech Stack

- **Language:** Python 3.x
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualisation & UI:** `streamlit`, `altair`, `matplotlib`, `seaborn`

---

## Project Structure

```text
CHURN-ANALYSIS/
├── .streamlit/
│   └── config.toml               # Streamlit UI theme configuration
├── app.py                        # Main Streamlit dashboard application
├── requirements.txt              # Pinned Python dependencies
├── churn_model.pkl               # Trained Random Forest classifier
├── scaler.pkl                    # Fitted StandardScaler
├── feature_names.pkl             # 23-column feature schema
├── model_metadata.json           # Model metrics and metadata
├── model_comparison.csv          # Evaluation summary table
├── telco_cleaned.csv             # Cleaned dataset for insights
└── README.md                     # Project documentation
```

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/taruncal/CHURN-ANALYSIS.git
   cd CHURN-ANALYSIS
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
  🚀 **(https://churn-analysis-hfzv3ra9z3zqoemj8k7rtr.streamlit.app/)**
   ```

4. Open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## Author

**Tarun Kumar Das**  
M.Tech — Computer Science & Engineering  
Inderprastha Engineering College, Ghaziabad (AKTU)
