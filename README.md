# Sales Forecasting and Prediction System Using Predictive Analytics

## Project Overview

The Sales Forecasting and Prediction System is a web-based application developed using Python and Streamlit. It applies Predictive Analytics through a Random Forest Regression model to analyze historical sales data and generate future sales forecasts.

The system provides an interactive dashboard where users can explore historical sales performance, manage sales datasets, generate forecasts, evaluate model performance, and view business recommendations.

## Features

- **Dashboard Overview** – Displays key sales performance indicators and historical sales trends.
- **Data Management** – Allows users to view, import, and download historical sales datasets.
- **Historical Sales Analysis** – Presents monthly sales trends and historical sales records.
- **Predictive Analytics** – Generates a 12-month sales forecast using a trained Random Forest Regression model.
- **Reports and Decision Support** – Displays model evaluation metrics, actual versus predicted sales, feature importance, and business recommendations.
- **User Management** – Supports account creation and user management for administrators.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib

## Dataset

The system uses the Sample Superstore dataset, containing historical retail transaction records. The data is processed and aggregated into monthly sales records for analysis and forecasting.

**Note:** The Sample Superstore dataset is a sample dataset and does not represent actual sales transactions from a real business.

## Predictive Analytics Model

The system uses a Random Forest Regression model to predict future monthly sales based on historical sales patterns.

The model uses the following prediction features:

- Month Number
- Month of Year
- Previous Month Sales
- Previous Year Sales

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/karenaroza04-svg/sales-forecasting-system.git
```

### 2. Navigate to the Project Folder

```bash
cd sales-forecasting-system
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install the Required Libraries

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Project Structure

```text
sales-forecasting-system/
│
├── data/
│   ├── monthly_sales.csv
│   ├── sales_forecast_2018.csv
│   ├── sample_superstore.csv
│   └── monthly_sales_backup.csv
│
├── app.py
├── main.py
├── explore_data.py
├── prepare_data.py
├── train_model.py
├── compare_models.py
├── forecast_sales.py
├── random_forest_model.py
├── random_forest_model.pkl
├── sales_prediction_model.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## Project Purpose

This project demonstrates the application of Predictive Analytics in sales forecasting. It aims to support data-driven decision-making by transforming historical sales data into meaningful visualizations, forecasts, and business insights.

## Developer

**Karen A. Aroza**

Bachelor of Science in Information Systems  
Caraga State University  
College of Computing and Information Sciences  
Butuan City, Philippines

## Academic Project

Final Laboratory Project – Business Intelligence and Analytics

**Instructor:** Paulo A. Duga, MSc.