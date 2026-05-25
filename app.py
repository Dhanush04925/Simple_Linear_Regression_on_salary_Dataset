import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Salary Prediction App",
    layout="centered"
)

# -----------------------------------
# LOAD CSS
# -----------------------------------

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# -----------------------------------
# TITLE
# -----------------------------------

st.markdown("""
<div class="card">
    <h1>Salary Prediction using Linear Regression</h1>
    <p>
        Predict <b>Salary</b> based on
        <b>Years of Experience</b>
    </p>
</div>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD DATA
# -----------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Salary_Data[1].csv")

df = load_data()

# -----------------------------------
# SHOW ORIGINAL COLUMN NAMES
# -----------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Original Dataset Columns")

st.write(df.columns.tolist())

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------
# CLEAN COLUMN NAMES
# -----------------------------------

df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
    .str.lower()
)

# -----------------------------------
# DATA CLEANING
# -----------------------------------

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove null values
df.dropna(inplace=True)

# Reset index
df.reset_index(drop=True, inplace=True)

# -----------------------------------
# SHOW CLEANED COLUMN NAMES
# -----------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Cleaned Column Names")

st.write(df.columns.tolist())

st.success("Data cleaned successfully!")

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------
# DATASET PREVIEW
# -----------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------
# AUTOMATIC COLUMN DETECTION
# -----------------------------------

# Detect experience column
experience_col = None

for col in df.columns:
    if "experience" in col:
        experience_col = col
        break

# Detect salary column
salary_col = None

for col in df.columns:
    if "salary" in col:
        salary_col = col
        break

# -----------------------------------
# CHECK COLUMNS
# -----------------------------------

if experience_col is None or salary_col is None:

    st.error("Could not find required columns in CSV file.")

    st.stop()

# -----------------------------------
# PREPARE DATA
# -----------------------------------

X = df[[experience_col]]

y = df[salary_col]

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# FEATURE SCALING
# -----------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# -----------------------------------
# TRAIN MODEL
# -----------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------------
# PREDICTIONS
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# MODEL METRICS
# -----------------------------------

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

adj_r2 = 1 - (
    (1 - r2) * (len(y_test) - 1)
    / (len(y_test) - X_test.shape[1] - 1)
)

# -----------------------------------
# VISUALIZATION
# -----------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Experience vs Salary")

fig, ax = plt.subplots()

# Scatter Plot
ax.scatter(
    df[experience_col],
    df[salary_col],
    alpha=0.7
)

# Regression Line
X_scaled = scaler.transform(X)

ax.plot(
    df[experience_col],
    model.predict(X_scaled),
    color="red"
)

ax.set_xlabel("Years of Experience")

ax.set_ylabel("Salary")

st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------
# MODEL PERFORMANCE
# -----------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Model Performance")

c1, c2 = st.columns(2)

c1.metric("MAE", f"{mae:.2f}")

c2.metric("RMSE", f"{rmse:.2f}")

c3, c4 = st.columns(2)

c3.metric("R² Score", f"{r2:.3f}")

c4.metric("Adjusted R²", f"{adj_r2:.3f}")

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------
# COEFFICIENT & INTERCEPT
# -----------------------------------

st.markdown(f"""
<div class="card">

<h3>Model Coefficient & Intercept</h3>
<p>
<b>Coefficient:</b> {model.coef_[0]:.3f}<br>
<b>Intercept:</b> {model.intercept_:.3f}
</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------------
# PREDICTION SECTION
# -----------------------------------

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("Predict Salary")

experience = st.slider(
    "Years of Experience",
    float(df[experience_col].min()),
    float(df[experience_col].max()),
    5.0
)

predicted_salary = model.predict(
    scaler.transform([[experience]])
)[0]

st.markdown(
    f"""
    <div class="prediction-box">
    Predicted Salary: ₹ {predicted_salary:,.2f}
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown('</div>', unsafe_allow_html=True)