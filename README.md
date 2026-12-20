# 🏠 Real Estate Investment Advisor

An end-to-end machine learning and visual analytics web application built with **Streamlit**, **Scikit-Learn**, and **LightGBM** to evaluate Indian residential properties for investment suitability and forecast 5-year capital appreciation.

## 📌 Overview

Evaluating residential real estate involves balancing location demand, per-square-foot pricing, property age, furnishing, and civic infrastructure. **Real Estate Investment Advisor** replaces subjective estimates with a dual-model ML pipeline trained on Indian housing market data:

1. **Investment Classification (`Good_Investment`):** Predicts whether a property is a financially sound investment (`1` = Good Investment, `0` = Not Recommended) alongside a confidence score (**Match Score %**).
2. **5-Year Valuation Regression (`Future_Price_5Y`):** Forecasts expected property market value five years ahead (in Lakhs ₹), calculating projected capital gain and percentage appreciation.

## ✨ Key Features

* **Live Investment Predictor**
  * 3-column input form covering **Location & Type** (cascading City → Locality and State filtering), **Size & Pricing** (BHK, SqFt, current price with real-time `₹ / SqFt` rate calculation, property age), and **Infrastructure & Amenities** (schools, hospitals, public transport ratings, parking, facing, owner type, availability).
  * Displays the investment recommendation, match score progress bar, 5-year valuation forecast, and a valuation summary comparing the property against the locality median price per SqFt.
* **Market Analytics Dashboard**
  * Exploratory visualizations built with **Matplotlib** and **Seaborn**:
    * Average Price in Lakhs by City (Bar Chart)
    * Price per SqFt Distribution by Property Type (Box Plot)
    * Transport Accessibility vs. Investment Potential (Grouped Count Plot)
    * Infrastructure Score vs. Price per SqFt (Scatter Plot)
* **Model Performance & Architecture**
  * Summarizes the preprocessing pipeline and MLflow evaluation setup while displaying the active `LGBMClassifier` and `LGBMRegressor` hyperparameters live.

## 🧠 Machine Learning Stack

* **Preprocessing (`ColumnTransformer`):** Bundles `StandardScaler` (numeric features) and `OneHotEncoder` (categorical features) inside Scikit-Learn `Pipeline` objects so live user inputs receive the exact same transformations learned during training.
* **Models (`LightGBM`):** `LGBMClassifier` (binary suitability + `predict_proba` confidence) and `LGBMRegressor` (5-year price forecast), benchmarked against `RandomForestClassifier` and `RandomForestRegressor`.
* **Experiment Tracking:** Logged with **MLflow** (Accuracy, F1-Score, ROC-AUC, RMSE, MAE, and R²).
* **Frontend & Serving:** **Streamlit** using `@st.cache_data` (dataset caching) and `@st.cache_resource` (shared model caching).

## 📂 Repository Structure

```text
Real-Estate-Investment-Advisor/
├── app.py                                  # Main Streamlit web application
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation
├── Data/
│   ├── india_housing_prices.csv            # Raw housing dataset
│   └── processed/
│       └── cleaned_housing_prices.csv      # Cleaned dataset used by app.py
├── models/
│   ├── best_classification_pipeline.pkl    # Serialized LightGBM classification pipeline
│   └── best_regression_pipeline.pkl        # Serialized LightGBM regression pipeline
└── Notebooks/
    └── real_state_advisor.ipynb            # EDA, preprocessing, training & MLflow logging
```

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/adityathakur8868/Real-Estate-Investment-Advisor.git](https://github.com/adityathakur8868/Real-Estate-Investment-Advisor.git)
   cd Real-Estate-Investment-Advisor
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(macOS note: LightGBM requires OpenMP—run `brew install libomp` if needed.)*

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.




