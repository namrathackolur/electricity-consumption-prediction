import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ======================================================
# PAGE SETTINGS
# ======================================================

st.set_page_config(
    page_title="Electricity Consumption Prediction",
    page_icon="⚡",
    layout="wide"
)

# ======================================================
# CUSTOM CSS
# ======================================================

st.markdown("""
<style>

/* Main app */
.stApp {
    background-color: #f8fafc;
}

/* ======================================================
SIDEBAR
====================================================== */

section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 3px solid #2563eb;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: white !important;
    font-weight: bold;
}

/* Radio menu buttons */
div[role="radiogroup"] label {
    background-color: #1f2937;
    padding: 12px;
    border-radius: 12px;
    margin-bottom: 10px;
}

/* Selected menu hover */
div[role="radiogroup"] label:hover {
    background-color: #2563eb;
}

/* File uploader */
section[data-testid="stSidebar"] .stFileUploader {
    background-color: #1f2937;
    padding: 15px;
    border-radius: 15px;
    border: 2px solid #2563eb;
}

/* Browse files button */
.stFileUploader button {
    background-color: #2563eb !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
}

/* ======================================================
HEADINGS
====================================================== */

h1, h2, h3, h4, h5, h6 {
    color: black !important;
    font-weight: bold !important;
}

/* Paragraph text */
p {
    color: black !important;
}

/* Labels */
label {
    color: black !important;
    font-weight: bold !important;
}

/* ======================================================
CARDS
====================================================== */

.box {
    background-color: white;
    padding: 25px;
    border-radius: 20px;
    border: 2px solid #dbeafe;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* ======================================================
BUTTONS
====================================================== */

.stButton > button {
    background: linear-gradient(90deg, #2563eb, #1e40af);
    color: white !important;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    border: none;
    padding: 12px;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #1e3a8a);
    color: white !important;
}

/* ======================================================
METRICS
====================================================== */

[data-testid="metric-container"] {
    background-color: white !important;
    border: 2px solid #2563eb !important;
    padding: 20px !important;
    border-radius: 15px !important;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.06);
}

/* Metric labels */
[data-testid="metric-container"] label {
    color: black !important;
    font-size: 18px !important;
    font-weight: bold !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: black !important;
    font-size: 40px !important;
    font-weight: bold !important;
}

/* Metric delta */
[data-testid="stMetricDelta"] {
    color: black !important;
}

/* ======================================================
DATAFRAME
====================================================== */

[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 15px;
}

/* ======================================================
SELECTBOX
====================================================== */

.stSelectbox label {
    color: black !important;
    font-weight: bold !important;
}

</style>
""", unsafe_allow_html=True)


# ======================================================
# TITLE SECTION
# ======================================================

st.markdown("""
<div style="background: linear-gradient(90deg, #2563eb, #1e3a8a);
padding: 35px;
border-radius: 25px;
text-align: center;
box-shadow: 0px 5px 20px rgba(0,0,0,0.2);
margin-bottom: 30px;">

<h1 style="color: white;
font-size: 50px;
font-weight: 900;
margin-bottom: 10px;">

⚡ ELECTRICITY CONSUMPTION PREDICTION SYSTEM ⚡

</h1>

<p style="color: #dbeafe;
font-size: 24px;
font-weight: bold;">

📊 Machine Learning based Household Electricity Usage Prediction

</p>

</div>
""", unsafe_allow_html=True)


# ======================================================
# SIDEBAR
# ======================================================

st.sidebar.title("⚙️ OPTIONS")

menu = st.sidebar.radio(
    "Select Section",
    [
        "📂 Upload Dataset",
        "📊 Dataset Preview",
        "📈 Model Performance",
        "📉 Graphs",
        "🔮 Prediction"
    ]
)


# ======================================================
# FILE UPLOAD
# ======================================================

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload Dataset",
    type=["csv", "txt"]
)


# ======================================================
# MAIN APP
# ======================================================

if uploaded_file is not None:

    # LOAD DATA
    data = pd.read_csv(uploaded_file)

    # REMOVE MISSING VALUES
    data = data.dropna()

    # SHOW COLUMN NAMES
    st.write("### 📋 Dataset Columns")
    st.write(data.columns)

    # CONVERT NUMERIC VALUES SAFELY
    for col in data.columns:
        try:
            data[col] = pd.to_numeric(data[col])
        except:
            pass

    # SELECT ONLY NUMERIC COLUMNS
    numeric_data = data.select_dtypes(include=np.number)

    # CHECK MINIMUM COLUMNS
    if numeric_data.shape[1] < 2:
        st.error("Dataset must contain at least 2 numeric columns.")
    else:

        # FEATURES & TARGET
        X = numeric_data.iloc[:, :-1]
        y = numeric_data.iloc[:, -1]

        # TRAIN TEST SPLIT
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        # MODEL
        model = RandomForestRegressor(
            n_estimators=50,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # METRICS
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        # ======================================================
        # MENU 1 : DATASET
        # ======================================================

        if menu == "📂 Upload Dataset":

            st.markdown('<div class="box">', unsafe_allow_html=True)

            st.success("✅ Dataset Loaded Successfully")

            st.write("### 📁 Dataset Shape")
            st.write(data.shape)

            st.markdown('</div>', unsafe_allow_html=True)

        # ======================================================
        # MENU 2 : PREVIEW
        # ======================================================

        elif menu == "📊 Dataset Preview":

            st.markdown('<div class="box">', unsafe_allow_html=True)

            st.subheader("📊 Dataset Preview")

            st.dataframe(data.head(20))

            st.markdown('</div>', unsafe_allow_html=True)

        # ======================================================
        # MENU 3 : PERFORMANCE
        # ======================================================

        elif menu == "📈 Model Performance":

            st.subheader("📈 Model Performance")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Mean Absolute Error", round(mae, 3))

            with col2:
                st.metric("R² Score", round(r2, 3))

        # ======================================================
        # MENU 4 : GRAPHS
        # ======================================================

        elif menu == "📉 Graphs":

            st.subheader("📉 Electricity Usage Graphs")

            graph_option = st.selectbox(
                "Select Graph",
                [
                    "Actual vs Predicted",
                    "Usage Trend",
                    "Bar Chart",
                    "Pie Chart"
                ]
            )

            # GRAPH 1
            if graph_option == "Actual vs Predicted":

                fig1, ax1 = plt.subplots(figsize=(12, 5))

                ax1.plot(y_test.values[:100], label='Actual')

                ax1.plot(predictions[:100], label='Predicted')

                ax1.set_title("Actual vs Predicted")

                ax1.legend()

                st.pyplot(fig1)

            # GRAPH 2
            elif graph_option == "Usage Trend":

                fig2, ax2 = plt.subplots(figsize=(12, 5))

                sample_data = y[:300]

                ax2.plot(sample_data)

                ax2.set_title("Usage Trend")

                st.pyplot(fig2)

            # GRAPH 3
            elif graph_option == "Bar Chart":

                avg_values = numeric_data.mean()[:5]

                fig3, ax3 = plt.subplots(figsize=(8, 5))

                ax3.bar(avg_values.index, avg_values.values)

                ax3.set_title("Average Values")

                plt.xticks(rotation=20)

                st.pyplot(fig3)

            # GRAPH 4
            elif graph_option == "Pie Chart":

                avg_values = numeric_data.mean()[:5]

                fig4, ax4 = plt.subplots(figsize=(7, 7))

                ax4.pie(
                    avg_values.values,
                    labels=avg_values.index,
                    autopct='%1.1f%%'
                )

                st.pyplot(fig4)

        # ======================================================
        # MENU 5 : PREDICTION
        # ======================================================

        elif menu == "🔮 Prediction":

            st.subheader("🔮 Predict Electricity Consumption")

            input_values = []

            cols = st.columns(2)

            feature_names = X.columns.tolist()

            for i, feature in enumerate(feature_names):

                with cols[i % 2]:

                    value = st.number_input(
                        f"Enter {feature}",
                        value=float(X[feature].mean())
                    )

                    input_values.append(value)

            if st.button("⚡ Predict"):

                input_data = pd.DataFrame(
                    [input_values],
                    columns=feature_names
                )

                result = model.predict(input_data)

                st.success(
                    f"⚡ Predicted Value: {result[0]:.3f}"
                )

else:

    st.markdown("""
    <div style="background-color:#dbeafe;
    padding:25px;
    border-radius:20px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
    color:#1e3a8a;
    border:2px solid #93c5fd;
    box-shadow:0px 4px 15px rgba(0,0,0,0.08);">

    📂 Upload your Dataset to Start Prediction ⚡

    </div>
    """, unsafe_allow_html=True)