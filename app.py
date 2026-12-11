import json
import hashlib
import secrets

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Sales Forecasting System",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HISTORICAL_PATH = DATA_DIR / "monthly_sales.csv"
FORECAST_PATH = DATA_DIR / "sales_forecast_2018.csv"
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"


# ---------------------------------------------------------
# PROFESSIONAL BUSINESS INTELLIGENCE THEME
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Main application */
    .stApp {
        background-color: #F4F7FB;
        color: #243247;
        font-family: "Segoe UI", sans-serif;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }

    /* Main headings */
    h1 {
        color: #142D4E !important;
        font-size: 2rem !important;
        font-weight: 750 !important;
        letter-spacing: -0.7px;
    }

    h2, h3 {
        color: #193B63 !important;
        font-weight: 650 !important;
    }

    p, label, .stMarkdown {
        color: #42526B;
    }

    /* Professional white sidebar */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5EAF1;
    }

    [data-testid="stSidebar"] > div {
        padding: 1rem 0.85rem;
    }

    /* Sidebar text */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #42526B;
    }

    /* Sidebar navigation buttons */
    [data-testid="stSidebar"] .stButton > button {
        min-height: 38px;
        text-align: left;
        justify-content: flex-start;
        border-radius: 8px;
        font-size: 13px;
        font-weight: 600;
        margin: 1px 0;
    }

    /* Active navigation */
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #EAF2FC;
        color: #2463A6;
        border: 1px solid #D8E6F7;
    }

    /* Inactive navigation */
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent;
        color: #53647A;
        border: 1px solid transparent;
    }

    /* Hover */
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #F0F5FB;
        color: #2463A6;
        border-color: #D8E6F7;
    }

    /* Sidebar dividers */
    [data-testid="stSidebar"] hr {
        border-color: #E8EDF4;
    }

    /* KPI metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5EAF1;
        border-radius: 12px;
        padding: 20px 18px;
        box-shadow: 0 2px 8px rgba(20, 45, 78, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #142D4E !important;
        font-weight: 750 !important;
        font-size: 1.65rem !important;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #D5DEEA;
        padding: 0.55rem 1rem;
        transition: all 0.2s ease;
    }

    .stButton > button[kind="primary"] {
        background-color: #2463A6;
        color: white;
        border: none;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #2463A6;
        color: #2463A6;
    }

    /* Input fields */
    .stTextInput input,
    .stSelectbox div[data-baseweb="select"],
    .stTextArea textarea {
        border-radius: 8px;
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #E5EAF1;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Dividers */
    hr {
        border-color: #E5EAF1;
    }

    /* Main action buttons */
    .stApp .stButton > button[kind="primary"],
    .stApp .stButton > button[kind="primary"] * {
        background-color: #2463A6 !important;
        color: #FFFFFF !important;
        border-color: #2463A6 !important;
    }

    /* Main action button hover */
    .stApp .stButton > button[kind="primary"]:hover,
    .stApp .stButton > button[kind="primary"]:hover * {
        background-color: #193B63 !important;
        color: #FFFFFF !important;
        border-color: #193B63 !important;
    }

    /* Sidebar active navigation */
    [data-testid="stSidebar"] .stButton > button[kind="primary"],
    [data-testid="stSidebar"] .stButton > button[kind="primary"] * {
        background-color: #EAF2FC !important;
        color: #2463A6 !important;
        border-color: #D8E6F7 !important;
    }

    /* Sidebar inactive navigation */
    [data-testid="stSidebar"] .stButton > button[kind="secondary"],
    [data-testid="stSidebar"] .stButton > button[kind="secondary"] * {
        background-color: #FFFFFF !important;
        color: #53647A !important;
    }  


    /* Compact vertical spacing */
    section.main [data-testid="stVerticalBlock"] {
        gap: 0.75rem;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.45rem;
    }

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# DATA HELPERS
# ---------------------------------------------------------
@st.cache_data
def load_historical_data():
    df = pd.read_csv(HISTORICAL_PATH)
    df["Month"] = pd.to_datetime(df["Month"])
    df["Total Sales"] = pd.to_numeric(df["Total Sales"], errors="coerce")
    df = df.dropna(subset=["Month", "Total Sales"])
    return df.sort_values("Month").reset_index(drop=True)


def make_forecast(history_df, model):
    """Generate a recursive 12-month forecast using the saved Random Forest model."""
    history = history_df["Total Sales"].astype(float).tolist()
    last_month = history_df["Month"].max()
    rows = []

    for step in range(1, 13):
        forecast_date = last_month + pd.DateOffset(months=step)
        model_input = pd.DataFrame([{
            "Month_Number": len(history) + 1,
            "Month_Of_Year": forecast_date.month,
            "Previous_Month_Sales": history[-1],
            "Previous_Year_Sales": history[-12]
        }])

        prediction = float(model.predict(model_input)[0])
        rows.append({
            "Month": forecast_date,
            "Predicted Sales": prediction
        })
        history.append(prediction)

    return pd.DataFrame(rows)


def money(value):
    return f"${value:,.2f}"


# ---------------------------------------------------------
# USER ACCOUNT MANAGEMENT
# ---------------------------------------------------------

USERS_FILE = BASE_DIR / "users.json"


def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        100000
    ).hex()

    return salt, hashed


def load_users():
    if not USERS_FILE.exists():
        salt, hashed = hash_password("Admin@12345")

        users = {
            "admin": {
                "salt": salt,
                "password": hashed,
                "role": "Administrator",
                "active": True
            }
        }

        save_users(users)
        return users

    with open(USERS_FILE, "r") as file:
        return json.load(file)


def save_users(users):
    with open(USERS_FILE, "w") as file:
        json.dump(users, file, indent=4)


def authenticate(username, password):
    users = load_users()
    account = users.get(username)

    if not account or not account.get("active", True):
        return False

    _, entered_hash = hash_password(password, account["salt"])

    return secrets.compare_digest(
        entered_hash,
        account["password"]
    )


# ---------------------------------------------------------
# LOAD EXISTING PROJECT DATA
# ---------------------------------------------------------
try:
    historical = load_historical_data()
except FileNotFoundError:
    st.error("Cannot find data/monthly_sales.csv. Check that your data folder is in the project directory.")
    st.stop()
except Exception as error:
    st.error(f"Could not load the historical data: {error}")
    st.stop()


# ---------------------------------------------------------
# LOGIN SCREEN
# ---------------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if not st.session_state.logged_in:

    st.title("Sales Forecasting System")
    st.subheader("User Login")
    st.write("Please sign in to access the application.")

    with st.form("login_form"):
        username_input = st.text_input("Username")
        password_input = st.text_input("Password", type="password")
        login_button = st.form_submit_button("Login")

        if login_button:
            if authenticate(username_input, password_input):
                st.session_state.logged_in = True
                st.session_state.username = username_input
                st.rerun()
            else:
                st.error("Invalid username or password.")

    st.info(
        "Initial administrator account: "
        "Username: admin | Password: Admin@12345. "
        "Change this password after your first login."
    )

    st.stop()


# ---------------------------------------------------------
# PROFESSIONAL SIDEBAR NAVIGATION
# ---------------------------------------------------------

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard Overview"

def navigate_to(selected_page):
    st.session_state.current_page = selected_page

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 8px 4px 12px 4px;">
            <div style="
                font-size: 21px;
                font-weight: 750;
                color: #142D4E;
                letter-spacing: -0.5px;">
                SALES INTELLIGENCE
            </div>
            <div style="
                font-size: 10px;
                font-weight: 600;
                color: #8292A8;
                letter-spacing: 1.5px;
                margin-top: 5px;">
                FORECASTING PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        """
        <div style="
            color: #8292A8;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.2px;
            margin: 8px 0 6px 4px;">
            WORKSPACE
        </div>
        """,
        unsafe_allow_html=True
    )

    pages = [
        "Dashboard Overview",
        "Data Management",
        "Historical Sales",
        "Predictive Analytics",
        "Reports & Decision Support",
        "User Management"
    ]

    for menu_page in pages:

        is_active = st.session_state.current_page == menu_page

        st.button(
            menu_page,
            key=f"nav_{menu_page}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=navigate_to,
            args=(menu_page,)
        )

    page = st.session_state.current_page

    st.divider()

    st.markdown(
        """
        <div style="
            color: #8292A8;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.2px;
            margin: 8px 0;">
            DATA SOURCE
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption("Sample Superstore")
    st.caption("Historical Period: 2014–2017")

    st.divider()

    st.markdown(
        """
        <div style="
            color: #8292A8;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.2px;
            margin-bottom: 10px;">
            ACCOUNT
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="
            color: #142D4E;
            font-size: 14px;
            font-weight: 650;
            padding: 5px 0 12px 0;">
            {st.session_state.username}
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "Log Out",
        key="logout_button",
        use_container_width=True
    ):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.current_page = "Dashboard Overview"
        st.rerun()


# ---------------------------------------------------------
# PAGE 1 - DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard Overview":
    st.title("Dashboard Overview")
    st.write("A summary of historical sales performance and the latest forecast.")

    total_sales = historical["Total Sales"].sum()
    average_sales = historical["Total Sales"].mean()
    best_row = historical.loc[historical["Total Sales"].idxmax()]

    try:
        existing_forecast = pd.read_csv(FORECAST_PATH)
        forecast_col = "Predicted Sales" if "Predicted Sales" in existing_forecast.columns else "Predicted_Sales"
        forecast_total = pd.to_numeric(existing_forecast[forecast_col], errors="coerce").sum()
    except Exception:
        forecast_total = None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Historical Sales", money(total_sales))
    c2.metric("Average Monthly Sales", money(average_sales))
    c3.metric("Highest Sales Month", best_row["Month"].strftime("%b %Y"))
    c4.metric("2018 Forecast Total", money(forecast_total) if forecast_total is not None else "Not generated")

    st.subheader("Historical Sales Trend")
    fig = px.line(historical, x="Month", y="Total Sales", markers=True)
    fig.update_layout(height=350, xaxis_title="Month", yaxis_title="Sales (USD)")
    st.plotly_chart(fig, use_container_width=True)

    yearly = historical.assign(Year=historical["Month"].dt.year).groupby("Year", as_index=False)["Total Sales"].sum()
    st.subheader("Yearly Sales")
    fig_year = px.bar(yearly, x="Year", y="Total Sales", text_auto=".2s")
    fig_year.update_layout(height=300, xaxis_title="Year", yaxis_title="Sales (USD)")
    st.plotly_chart(fig_year, use_container_width=True)


# ---------------------------------------------------------
# PAGE 2 - DATA MANAGEMENT
# ---------------------------------------------------------
elif page == "Data Management":
    st.title("Data Management")
    st.write("View, import, and manage the historical sales dataset.")

    if st.session_state.get("import_success", False):
        st.success("Sales dataset imported successfully!")
        st.session_state["import_success"] = False

    st.subheader("Current Historical Dataset")

    st.write(
        f"Records: {len(historical)} | "
        f"Date range: {historical['Month'].min():%b %Y} – "
        f"{historical['Month'].max():%b %Y}"
    )

    st.dataframe(
        historical,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Historical Sales CSV",
        data=historical.to_csv(index=False).encode("utf-8"),
        file_name="monthly_sales.csv",
        mime="text/csv"
    )

    st.divider()
    st.subheader("Import Sales Data")

    uploaded_file = st.file_uploader(
        "Choose a sales CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)

            # Standardize column names
            uploaded_df.columns = [
                str(col).strip() for col in uploaded_df.columns
            ]

            if {"Month", "Total Sales"}.issubset(uploaded_df.columns):
                processed = uploaded_df[["Month", "Total Sales"]].copy()

            elif {"Order Date", "Sales"}.issubset(uploaded_df.columns):
                processed = uploaded_df[["Order Date", "Sales"]].copy()
                processed.columns = ["Month", "Total Sales"]

            else:
                st.error(
                    "Invalid CSV format. Required columns are "
                    "'Month' and 'Total Sales' or "
                    "'Order Date' and 'Sales'."
                )
                processed = None

            if processed is not None:
                processed["Month"] = pd.to_datetime(
                    processed["Month"], errors="coerce"
                )
                processed["Total Sales"] = pd.to_numeric(
                    processed["Total Sales"], errors="coerce"
                )

                processed = processed.dropna(
                    subset=["Month", "Total Sales"]
                )

                if processed.empty:
                    st.error("No valid sales records were found.")

                else:
                    processed["Month"] = (
                        processed["Month"].dt.to_period("M").dt.to_timestamp()
                    )

                    processed = (
                        processed.groupby("Month", as_index=False)["Total Sales"]
                        .sum()
                        .sort_values("Month")
                        .reset_index(drop=True)
                    )

                    st.success(
                        f"File validated: {len(processed)} monthly records."
                    )

                    st.subheader("Processed Data Preview")
                    st.dataframe(
                        processed,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.warning(
                        "Importing will replace the current historical "
                        "monthly sales dataset."
                    )

                    if st.button("Import and Save Dataset", type="primary"):
                        processed.to_csv(HISTORICAL_PATH, index=False)
                        load_historical_data.clear()
                        st.toast("Sales dataset imported successfully!", icon="✅")

        except Exception as error:
            st.error(f"Unable to process the CSV file: {error}")


# ---------------------------------------------------------
# PAGE 3 - HISTORICAL SALES
# ---------------------------------------------------------
elif page == "Historical Sales":
    st.title("Historical Sales Analysis")
    st.write("Explore monthly sales performance across the available historical period.")

    years = sorted(historical["Month"].dt.year.unique().tolist())
    selected_year = st.selectbox("Choose year", ["All Years"] + years)

    if selected_year == "All Years":
        view = historical.copy()
    else:
        view = historical[historical["Month"].dt.year == selected_year].copy()

    a, b, c = st.columns(3)
    a.metric("Sales in Selected Period", money(view["Total Sales"].sum()))
    b.metric("Average Monthly Sales", money(view["Total Sales"].mean()))
    c.metric("Highest Monthly Sales", money(view["Total Sales"].max()))

    st.subheader("Monthly Sales Trend")
    fig = px.line(view, x="Month", y="Total Sales", markers=True)
    fig.update_layout(height=400, xaxis_title="Month", yaxis_title="Sales (USD)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Sales Records")
    st.dataframe(view, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# PAGE 4 - PREDICTIVE ANALYTICS
# ---------------------------------------------------------
elif page == "Predictive Analytics":
    st.title("Predictive Analytics")
    st.write("Generate a 12-month sales forecast using the trained Random Forest Regression model.")

    st.info("The model uses month number, month of year, previous month's sales, and previous year's sales as prediction features.")

    if not MODEL_PATH.exists():
        st.error("The trained model file random_forest_model.pkl is missing from the project folder.")
    else:
        if st.button("Generate 12-Month Sales Forecast", type="primary"):
            try:
                model = joblib.load(MODEL_PATH)
                forecast_df = make_forecast(historical, model)
                forecast_df.to_csv(FORECAST_PATH, index=False)
                st.session_state["generated_forecast"] = forecast_df
                st.success("Forecast generated and saved successfully.")
            except Exception as error:
                st.error(f"Forecast generation failed: {error}")

        if "generated_forecast" in st.session_state:
            forecast_df = st.session_state["generated_forecast"]
        elif FORECAST_PATH.exists():
            forecast_df = pd.read_csv(FORECAST_PATH)
            forecast_df["Month"] = pd.to_datetime(forecast_df["Month"])
            sales_col = "Predicted Sales" if "Predicted Sales" in forecast_df.columns else "Predicted_Sales"
            forecast_df = forecast_df.rename(columns={sales_col: "Predicted Sales"})
        else:
            forecast_df = None

        if forecast_df is not None:
            forecast_df["Month"] = pd.to_datetime(forecast_df["Month"])
            forecast_df["Predicted Sales"] = pd.to_numeric(forecast_df["Predicted Sales"], errors="coerce")

            f1, f2 = st.columns(2)
            f1.metric("Total Forecast Sales", money(forecast_df["Predicted Sales"].sum()))
            f2.metric("Average Forecast per Month", money(forecast_df["Predicted Sales"].mean()))

            st.subheader("Forecast Visualization")
            fig = px.line(forecast_df, x="Month", y="Predicted Sales", markers=True)
            fig.update_layout(height=400, xaxis_title="Forecast Month", yaxis_title="Predicted Sales (USD)")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Forecast Values")
            st.dataframe(forecast_df, use_container_width=True, hide_index=True)

            st.download_button(
                "Download Forecast CSV",
                data=forecast_df.to_csv(index=False).encode("utf-8"),
                file_name="sales_forecast.csv",
                mime="text/csv"
            )


# ---------------------------------------------------------
# PAGE 5 - REPORTS AND DECISION SUPPORT
# ---------------------------------------------------------
elif page == "Reports & Decision Support":
    st.title("Reports & Decision Support")
    st.write("Model evaluation and business recommendations based on historical sales data.")

    # Recreate the Random Forest evaluation dataset
    evaluation_data = historical.copy()
    evaluation_data = evaluation_data.sort_values("Month").reset_index(drop=True)

    evaluation_data["Month_Number"] = np.arange(1, len(evaluation_data) + 1)
    evaluation_data["Month_Of_Year"] = evaluation_data["Month"].dt.month
    evaluation_data["Previous_Month_Sales"] = evaluation_data["Total Sales"].shift(1)
    evaluation_data["Previous_Year_Sales"] = evaluation_data["Total Sales"].shift(12)
    evaluation_data = evaluation_data.dropna().reset_index(drop=True)

    features = [
        "Month_Number",
        "Month_Of_Year",
        "Previous_Month_Sales",
        "Previous_Year_Sales"
    ]

    X = evaluation_data[features]
    y = evaluation_data["Total Sales"]

    X_train = X.iloc[:24]
    X_test = X.iloc[24:]
    y_train = y.iloc[:24]
    y_test = y.iloc[24:]

    # Load the trained model and calculate actual test results
    try:
        model = joblib.load(MODEL_PATH)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        st.subheader("Random Forest Model Evaluation")

        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Absolute Error (MAE)", f"${mae:,.2f}")
        m2.metric("Root Mean Squared Error (RMSE)", f"${rmse:,.2f}")
        m3.metric("R-squared (R²)", f"{r2:.4f}")

        st.caption(
            f"Training records: {len(X_train)} | "
            f"Testing records: {len(X_test)}"
        )

        # Actual vs predicted results
        results = pd.DataFrame({
            "Month": evaluation_data["Month"].iloc[24:].values,
            "Actual Sales": y_test.values,
            "Predicted Sales": predictions
        })

        st.subheader("Actual vs. Predicted Sales")

        comparison = results.melt(
            id_vars="Month",
            value_vars=["Actual Sales", "Predicted Sales"],
            var_name="Sales Type",
            value_name="Sales"
        )

        fig = px.line(
            comparison,
            x="Month",
            y="Sales",
            color="Sales Type",
            markers=True,
            title="Actual Sales Compared with Model Predictions"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(results, use_container_width=True, hide_index=True)

        # Feature importance from the actual trained model
        st.subheader("Random Forest Feature Importance")

        importance = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_ * 100
        }).sort_values("Importance", ascending=True)

        fig_importance = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            text="Importance",
            title="Contribution of Each Prediction Feature"
        )
        fig_importance.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )
        st.plotly_chart(fig_importance, use_container_width=True)

        # Data-driven interpretation
        st.subheader("Key Findings")

        best_feature = importance.iloc[-1]["Feature"]

        st.write(
            f"- The model was evaluated using {len(y_test)} historical test records."
        )
        st.write(
            f"- The model's average absolute prediction error was ${mae:,.2f}."
        )
        st.write(
            f"- The R-squared value was {r2:.4f}, indicating the model's "
            "goodness of fit on this test period."
        )
        st.write(
            f"- The most influential prediction feature was **{best_feature}**."
        )

        st.subheader("Business Recommendations")

        st.write(
            "1. Use the monthly forecasts as estimates when planning inventory "
            "and business resources."
        )
        st.write(
            "2. Compare actual sales with predicted sales regularly to identify "
            "unexpected changes in performance."
        )
        st.write(
            "3. Retrain and reevaluate the model when additional historical "
            "sales records become available."
        )

        st.warning(
            "Predictions are estimates, not guarantees. The evaluation uses "
            "a limited historical dataset and one 12-month testing period."
        )

        st.download_button(
            "Download Model Evaluation Results",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="model_evaluation_results.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(f"Unable to evaluate the model: {error}")


# ---------------------------------------------------------
# PAGE 6 - USER MANAGEMENT (BASIC PLACEHOLDER)
# ---------------------------------------------------------
elif page == "User Management":
    st.title("User Management")

    if load_users()[st.session_state.username]["role"] != "Administrator":
        st.warning("Only administrators can access user management.")
        st.stop()

    st.write("Create and manage system user accounts.")

    users = load_users()

    st.subheader("Create New Account")

    with st.form("create_user_form"):
        new_username = st.text_input("New Username")
        new_password = st.text_input("New Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")

        role = st.selectbox(
            "Account Role",
            ["Standard User", "Administrator"]
        )

        create_button = st.form_submit_button("Create Account")

        if create_button:
            if not new_username.strip() or not new_password:
                st.error("Please complete all required fields.")

            elif new_username in users:
                st.error("Username already exists.")

            elif new_password != confirm_password:
                st.error("Passwords do not match.")

            elif len(new_password) < 8:
                st.error("Password must contain at least 8 characters.")

            else:
                salt, hashed = hash_password(new_password)

                users[new_username] = {
                    "salt": salt,
                    "password": hashed,
                    "role": role,
                    "active": True
                }

                save_users(users)
                st.success("Account created successfully.")
                st.rerun()

    st.divider()
    st.subheader("Registered Users")

    users = load_users()

    display_users = pd.DataFrame([
        {
            "Username": username,
            "Role": details["role"],
            "Status": "Active" if details.get("active", True) else "Inactive"
        }
        for username, details in users.items()
    ])

    st.dataframe(
        display_users,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Remove User Account")

    removable_users = [
        username for username in users
        if username != st.session_state.username
    ]

    if removable_users:
        selected_user = st.selectbox(
            "Select account to remove",
            removable_users
        )

        if st.button("Remove Selected User", type="primary"):
            target = users[selected_user]

            # Prevent deleting the last administrator
            admin_count = sum(
                1 for account in users.values()
                if account["role"] == "Administrator"
                and account.get("active", True)
            )

            if (
                target["role"] == "Administrator"
                and admin_count <= 1
            ):
                st.error(
                    "Cannot remove the last administrator account."
                )
            else:
                del users[selected_user]
                save_users(users)
                st.success(
                    f"User '{selected_user}' removed successfully!"
                )
                st.rerun()
    else:
        st.info("No other user accounts available for removal.")
