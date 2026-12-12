from pathlib import Path
from datetime import datetime
import sqlite3

import joblib
import pandas as pd
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION AND PATHS
# ============================================================
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest_churn_pipeline.joblib"
DB_PATH = BASE_DIR / "customer_churn.db"

# IBM Telco Customer Churn model input schema.
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
MODEL_FEATURES = CATEGORICAL_FEATURES[:4] + ["SeniorCitizen", "tenure"] + CATEGORICAL_FEATURES[4:] + ["MonthlyCharges", "TotalCharges"]

# ============================================================
# 2. CUSTOM STYLING
# ============================================================
st.markdown(
    """
    <style>
    .stApp { background: #0f172a; }
    [data-testid="stSidebar"] { background: #1e293b; }
    [data-testid="stMetric"] {
        background: #1e293b; border: 1px solid #475569;
        padding: 18px; border-radius: 12px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
        color: #f8fafc !important;
    }
    h1, h2, h3 { color: #f8fafc; }
    div.stButton > button, div.stFormSubmitButton > button {
        width: 100%; border-radius: 8px; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. MODEL LOADING
# ============================================================
@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.info("Confirm that models/random_forest_churn_pipeline.joblib exists.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()

# ============================================================
# 4. SQLITE DATABASE FUNCTIONS
# ============================================================
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def initialize_database():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_time TEXT NOT NULL,
                predicted_churn INTEGER NOT NULL,
                churn_probability REAL NOT NULL,
                risk_category TEXT NOT NULL,
                contract TEXT,
                tenure INTEGER,
                monthly_charges REAL,
                internet_service TEXT
            )
            """
        )


def save_prediction(prediction: int, probability: float, risk: str, customer: pd.DataFrame):
    row = customer.iloc[0]
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                prediction_time, predicted_churn, churn_probability, risk_category,
                contract, tenure, monthly_charges, internet_service
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                int(prediction), float(probability), risk,
                str(row["Contract"]), int(row["tenure"]),
                float(row["MonthlyCharges"]), str(row["InternetService"]),
            ),
        )


def load_prediction_history() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT * FROM prediction_history ORDER BY id DESC", conn
        )


@st.cache_data
def load_customer_data(db_path: str, modified_time: float):
    """Load the customers table created during the notebook's SQLite analysis."""
    try:
        with sqlite3.connect(db_path) as conn:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table'", conn
            )["name"].tolist()
            if "customers" not in tables:
                return None
            frame = pd.read_sql_query("SELECT * FROM customers", conn)
        if "Churn" in frame.columns:
            if frame["Churn"].dtype == object:
                frame["Churn"] = frame["Churn"].astype(str).str.strip().map(
                    {"Yes": 1, "No": 0, "1": 1, "0": 0}
                )
            frame["Churn"] = pd.to_numeric(frame["Churn"], errors="coerce")
        return frame
    except (sqlite3.Error, pd.errors.DatabaseError, OSError):
        return None


initialize_database()
data = load_customer_data(str(DB_PATH), DB_PATH.stat().st_mtime if DB_PATH.exists() else 0.0)

# ============================================================
# 5. SHARED HELPERS
# ============================================================
def format_churn_column(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "Churn" in result.columns:
        if result["Churn"].dtype == object:
            result["Churn"] = result["Churn"].astype(str).str.strip().map(
                {"Yes": 1, "No": 0, "1": 1, "0": 0}
            )
        result["Churn"] = pd.to_numeric(result["Churn"], errors="coerce")
    return result


def churn_rate_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        frame.groupby(column, dropna=False)["Churn"]
        .agg(total_customers="count", churned_customers="sum", churn_rate="mean")
        .reset_index()
        .assign(churn_rate=lambda x: x["churn_rate"] * 100)
        .sort_values("churn_rate", ascending=False)
    )


def get_positive_class_probability(estimator, features: pd.DataFrame) -> float:
    probabilities = estimator.predict_proba(features)[0]
    classes = list(getattr(estimator, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else len(probabilities) - 1
    return float(probabilities[positive_index])


def risk_from_probability(probability: float) -> str:
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"

# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("📊 Churn Intelligence")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Predict Customer Churn",
        "Business Analytics",
        "Prediction History",
        "About Project",
    ],
)
st.sidebar.divider()
st.sidebar.markdown(
    "### Technologies\n"
    "- Python and Pandas\n"
    "- Scikit-learn pipelines\n"
    "- SQLite\n"
    "- Streamlit\n"
    "- IBM Telco Churn dataset"
)
st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction | 2026")

# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================
if page == "Dashboard Overview":
    st.title("Customer Churn Intelligence Dashboard")
    st.write("Explore customer attrition patterns in the IBM Telco Customer Churn dataset.")

    if data is None or "Churn" not in data.columns:
        st.warning(
            "Customer analytics are not available. The app could not find a valid "
            "'customers' table in customer_churn.db. Run the notebook's SQLite "
            "export/import step to populate it. Prediction remains available."
        )
    else:
        clean_data = format_churn_column(data).dropna(subset=["Churn"])
        total = len(clean_data)
        churned = int(clean_data["Churn"].sum())
        retained = total - churned
        rate = (churned / total * 100) if total else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{total:,}")
        c2.metric("Churned Customers", f"{churned:,}")
        c3.metric("Retained Customers", f"{retained:,}")
        c4.metric("Churn Rate", f"{rate:.2f}%")
        st.divider()

        left, right = st.columns(2)
        with left:
            st.subheader("Customer Churn Distribution")
            distribution = pd.DataFrame(
                {"Customer Status": ["Churned", "Retained"], "Customers": [churned, retained]}
            ).set_index("Customer Status")
            st.bar_chart(distribution)
        with right:
            st.subheader("Churn Rate by Contract")
            if "Contract" in clean_data.columns:
                contract_stats = churn_rate_by(clean_data, "Contract")
                st.bar_chart(contract_stats.set_index("Contract")["churn_rate"])
                st.dataframe(contract_stats.round(2), hide_index=True, width="stretch")

        if "InternetService" in clean_data.columns:
            st.subheader("Churn Rate by Internet Service")
            internet_stats = churn_rate_by(clean_data, "InternetService")
            st.bar_chart(internet_stats.set_index("InternetService")["churn_rate"])

# ============================================================
# 8. CUSTOMER CHURN PREDICTION
# ============================================================
elif page == "Predict Customer Churn":
    st.title("🔍 Customer Churn Prediction")
    st.write("Enter a customer's service and billing details to estimate churn probability.")

    with st.form("customer_prediction_form"):
        st.subheader("Customer Profile")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with col2:
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        with col3:
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )

        st.subheader("Billing Information")
        bill1, bill2 = st.columns(2)
        with bill1:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
        with bill2:
            default_total = float(tenure * monthly_charges)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=default_total, step=1.0)

        submitted = st.form_submit_button("Predict Customer Churn", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": int(senior),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }])

        try:
            # Keep the original training column names and order expected by the pipeline.
            customer = customer[MODEL_FEATURES]
            prediction = int(model.predict(customer)[0])
            probability = get_positive_class_probability(model, customer)
            risk = risk_from_probability(probability)
            save_prediction(prediction, probability, risk, customer)

            st.divider()
            st.subheader("Prediction Result")
            result1, result2 = st.columns(2)
            with result1:
                if prediction == 1:
                    st.error("⚠️ Customer likely to churn")
                else:
                    st.success("✅ Customer likely to stay")
            with result2:
                st.metric("Churn Probability", f"{probability * 100:.2f}%")

            if risk == "High":
                st.error("High Churn Risk")
                recommendation = "Prioritize retention outreach and investigate contract, service, and billing concerns."
            elif risk == "Medium":
                st.warning("Medium Churn Risk")
                recommendation = "Monitor customer engagement and consider a personalized retention offer."
            else:
                st.success("Low Churn Risk")
                recommendation = "Continue regular customer engagement and service monitoring."

            st.write(f"**Risk Category:** {risk}")
            st.progress(probability)
            st.info(f"**Suggested Action:** {recommendation}")
            st.success("Prediction successfully saved to SQLite history.")
            st.caption(
                "Risk bands are illustrative business thresholds: Low < 35%, "
                "Medium 35–65%, High ≥ 65%. The churn label is produced by the "
                "saved pipeline's own classification threshold."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.caption("Check that the saved pipeline was trained with the IBM Telco feature schema.")

# ============================================================
# 9. BUSINESS ANALYTICS
# ============================================================
elif page == "Business Analytics":
    st.title("📈 Business Analytics")
    if data is None or "Churn" not in data.columns:
        st.warning("Customer analytics are unavailable because the 'customers' table was not found in customer_churn.db.")
    else:
        clean_data = format_churn_column(data).dropna(subset=["Churn"])
        if "Contract" in clean_data.columns:
            st.subheader("Churn Analysis by Contract")
            contract_analysis = churn_rate_by(clean_data, "Contract")
            st.dataframe(contract_analysis.round(2), hide_index=True, width="stretch")

        if "tenure" in clean_data.columns:
            st.subheader("Churn Analysis by Tenure")
            tenure_data = clean_data.copy()
            tenure_data["Tenure Group"] = pd.cut(
                tenure_data["tenure"],
                bins=[-1, 12, 24, 48, 72],
                labels=["0–12 months", "13–24 months", "25–48 months", "49–72 months"],
            )
            tenure_stats = churn_rate_by(tenure_data.dropna(subset=["Tenure Group"]), "Tenure Group")
            st.bar_chart(tenure_stats.set_index("Tenure Group")["churn_rate"])
            st.dataframe(tenure_stats.round(2), hide_index=True, width="stretch")

        if "InternetService" in clean_data.columns:
            st.subheader("Churn Analysis by Internet Service")
            internet_stats = churn_rate_by(clean_data, "InternetService")
            st.bar_chart(internet_stats.set_index("InternetService")["churn_rate"])
            st.dataframe(internet_stats.round(2), hide_index=True, width="stretch")

        st.subheader("Customer Dataset Preview")
        st.dataframe(clean_data.head(20), hide_index=True, width="stretch")

# ============================================================
# 10. PREDICTION HISTORY
# ============================================================
elif page == "Prediction History":
    st.title("📋 Customer Prediction History")
    history = load_prediction_history()
    if not history.empty:
        total_predictions = len(history)
        churn_predictions = int(history["predicted_churn"].sum())
        high_risk = int((history["risk_category"] == "High").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Predictions", f"{total_predictions:,}")
        c2.metric("Predicted Churn", f"{churn_predictions:,}")
        c3.metric("High Risk Customers", f"{high_risk:,}")
        st.divider()
        st.subheader("Prediction Records")
        display_history = history.copy()
        display_history["predicted_churn"] = display_history["predicted_churn"].map({0: "Retained", 1: "Churned"})
        display_history["churn_probability"] = (display_history["churn_probability"] * 100).round(2)
        display_history = display_history.rename(columns={
            "id": "ID", "prediction_time": "Prediction Time",
            "predicted_churn": "Predicted Outcome", "churn_probability": "Churn Probability (%)",
            "risk_category": "Risk Category", "contract": "Contract",
            "tenure": "Tenure (months)", "monthly_charges": "Monthly Charges ($)",
            "internet_service": "Internet Service",
        })
        st.dataframe(display_history, hide_index=True, width="stretch")
        st.download_button(
            "Download Prediction History CSV",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="customer_prediction_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No prediction records available yet. Make a prediction to populate this page.")

# ============================================================
# 11. ABOUT PROJECT
# ============================================================
elif page == "About Project":
    st.title("About the Project")
    st.markdown(
        """
        ## Customer Churn Prediction
        This project uses the **IBM Telco Customer Churn** dataset to identify
        customers who may discontinue their telecommunications services.

        ### Project workflow
        1. Data cleaning and missing-value handling
        2. Exploratory data analysis using Pandas, Matplotlib, and Seaborn
        3. Categorical encoding and numerical feature preprocessing
        4. Logistic Regression and Random Forest model development
        5. Hyperparameter tuning and threshold analysis
        6. Evaluation using accuracy, precision, recall, and F1-score
        7. SQLite-based customer analytics and prediction history
        8. Interactive Streamlit dashboard for churn-risk estimation

        ### Technologies
        Python · Pandas · Seaborn · Scikit-learn · SQLite · Streamlit · Joblib
        """
    )
    st.subheader("Held-out Random Forest evaluation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", "75%")
    c2.metric("Precision", "52%")
    c3.metric("Recall", "78%")
    c4.metric("F1-score", "63%")
    st.caption("Rounded test-set metrics from the model evaluation shared for this project. Results depend on the selected classification threshold.")

# ============================================================
# 12. FOOTER
# ============================================================
st.sidebar.divider()
st.sidebar.caption("Customer Churn Intelligence | Machine Learning Project")

