import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Student Performance Portal",
    page_icon="🎓",
    layout="centered"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
.stApp {
    background-color: #f1f5ff;
}

.main-title {
    background: #24408f;
    color: white;
    padding: 45px 20px;
    text-align: center;
    border-radius: 0 0 20px 20px;
}

.main-title h1 {
    font-size: 42px;
}

.card {
    background: white;
    padding: 30px;
    border-radius: 20px;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.10);
    margin-top: 30px;
}

.result {
    background: #e8f5e9;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown("""
<div class="main-title">
    <h1>🎓 Student Performance Portal</h1>
    <p>AI-Based Student Performance Prediction & Early Warning System</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="card">
<h2>Student Performance Entry</h2>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# Dataset
# -----------------------------
data_url = "https://raw.githubusercontent.com/brian-yu/b622b1119fc0f6913aacc416eede9777/master/studentperformance.csv"

try:
    df = pd.read_csv(data_url)
except:
    # Backup dataset URL
    data_url = "https://raw.githubusercontent.com/Jayita11/EDA-Student-Exam-Performance/main/StudentsPerformance.csv"
    df = pd.read_csv(data_url)

# -----------------------------
# Prepare Dataset
# -----------------------------
X = df[
    [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
        "reading score",
        "writing score"
    ]
]

y = df["math score"]

categorical_columns = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course"
]

numeric_columns = [
    "reading score",
    "writing score"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)

# -----------------------------
# Train Model
# -----------------------------
model.fit(X, y)

# -----------------------------
# Input Form
# -----------------------------
student_name = st.text_input("Student Name")

gender = st.selectbox(
    "Gender",
    ["female", "male"]
)

race = st.selectbox(
    "Race / Ethnicity",
    ["group A", "group B", "group C", "group D", "group E"]
)

parent_education = st.selectbox(
    "Parental Level of Education",
    [
        "bachelor's degree",
        "some college",
        "master's degree",
        "associate's degree",
        "high school",
        "some high school"
    ]
)

lunch = st.selectbox(
    "Lunch",
    ["standard", "free/reduced"]
)

test_prep = st.selectbox(
    "Test Preparation Course",
    ["completed", "none"]
)

reading_score = st.number_input(
    "Reading Score",
    min_value=0,
    max_value=100,
    value=70
)

writing_score = st.number_input(
    "Writing Score",
    min_value=0,
    max_value=100,
    value=70
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict Performance", use_container_width=True):

    if student_name.strip() == "":
        st.warning("Please enter Student Name.")
    else:

        input_data = pd.DataFrame({
            "gender": [gender],
            "race/ethnicity": [race],
            "parental level of education": [parent_education],
            "lunch": [lunch],
            "test preparation course": [test_prep],
            "reading score": [reading_score],
            "writing score": [writing_score]
        })

        prediction = model.predict(input_data)[0]

        prediction = max(0, min(100, prediction))

        # Performance level
        if prediction >= 75:
            level = "Excellent 🌟"
            message = "Student is performing very well."
        elif prediction >= 60:
            level = "Good 👍"
            message = "Student is performing well."
        elif prediction >= 40:
            level = "Average 📚"
            message = "Student needs some academic improvement."
        else:
            level = "Needs Attention ⚠️"
            message = "Student may need early academic support."

        st.markdown("---")

        st.success(f"Prediction completed for **{student_name}**")

        st.markdown(
            f"""
            <div class="result">
                <h2>Predicted Math Score</h2>
                <h1>{prediction:.2f} / 100</h1>
                <h2>{level}</h2>
                <p>{message}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Early Warning System
        
           st.subheader("⚠️ Early Warning System")

      if prediction >= 75:

    risk_level = "🟢 LOW RISK"
    risk_message = "Student is performing well and is not currently at academic risk."

    st.success(risk_level)
    st.info("✅ Recommendation: Keep maintaining the current study performance.")

elif prediction >= 50:

    risk_level = "🟡 MEDIUM RISK"
    risk_message = "Student may need some academic improvement."

    st.warning(risk_level)
    st.info("📚 Recommendation: Increase study time and practice regularly.")

else:

    risk_level = "🔴 HIGH RISK"
    risk_message = "Student may require immediate academic support."

    st.error(risk_level)
    st.warning("⚠️ Recommendation: Provide additional academic support and monitor the student's progress.")

st.write(risk_message)
# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.caption(
    "Student Performance Prediction System | Machine Learning Project"
)
