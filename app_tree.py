import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

st.set_page_config(page_title="Diabetes Classification", page_icon="🌳", layout="wide")
st.title("🌳 Diabetes Classification using Decision Tree")
st.write("Educational demonstration using a Decision Tree Classifier.")
st.warning("This app uses a synthetic classroom dataset. It is not a medical tool and must not be used for diagnosis or treatment decisions.")

st.info("Upload `diabetes_classification_100_records.csv`. The CSV must contain the eight input features and an `Outcome` column (0 = No Diabetes, 1 = Diabetes).")
uploaded = st.file_uploader("Upload diabetes CSV dataset", type=["csv"])
if uploaded is None:
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Unable to read CSV: {e}")
    st.stop()

features = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
required = features + ["Outcome"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {', '.join(missing)}")
    st.write("Columns found:", list(df.columns))
    st.stop()

df = df[required].copy()
for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna()
df = df[df["Outcome"].isin([0, 1])]
if len(df) < 10 or df["Outcome"].nunique() != 2 or df["Outcome"].value_counts().min() < 2:
    st.error("Dataset must have at least 10 valid rows and at least 2 examples for each Outcome class (0 and 1).")
    st.stop()

st.subheader("Dataset overview")
a, b, c = st.columns(3)
a.metric("Valid records", len(df))
b.metric("No Diabetes", int((df.Outcome == 0).sum()))
c.metric("Diabetes", int((df.Outcome == 1).sum()))

with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)

st.subheader("Class distribution")
st.bar_chart(df["Outcome"].value_counts().sort_index().rename(index={0:"No Diabetes",1:"Diabetes"}))

X = df[features]
y = df["Outcome"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("Model evaluation")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.2%}")
m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.2%}")

with st.expander("Classification report"):
    report = classification_report(y_test, y_pred, labels=[0,1], target_names=["No Diabetes","Diabetes"], output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

cm = confusion_matrix(y_test, y_pred, labels=[0,1])
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Diabetes","Diabetes"],
            yticklabels=["No Diabetes","Diabetes"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)
plt.close(fig)

with st.expander("Decision Tree visualization"):
    fig2, ax2 = plt.subplots(figsize=(18, 9))
    plot_tree(model, feature_names=features, class_names=["No Diabetes","Diabetes"],
              filled=True, rounded=True, fontsize=8, ax=ax2)
    st.pyplot(fig2)
    plt.close(fig2)

st.divider()
st.subheader("Predict for a sample input")
st.caption("Enter sample feature values. The result is only a classroom model demonstration, not a health assessment.")
with st.form("prediction_form"):
    c1, c2, c3, c4 = st.columns(4)
    pregnancies = c1.number_input("Pregnancies", min_value=0, max_value=30, value=2)
    glucose = c2.number_input("Glucose", min_value=0.0, value=125.0)
    blood_pressure = c3.number_input("BloodPressure", min_value=0.0, value=74.0)
    skin = c4.number_input("SkinThickness", min_value=0.0, value=25.0)
    c5, c6, c7, c8 = st.columns(4)
    insulin = c5.number_input("Insulin", min_value=0.0, value=90.0)
    bmi = c6.number_input("BMI", min_value=0.0, value=28.5)
    dpf = c7.number_input("DiabetesPedigreeFunction", min_value=0.0, value=0.35, step=0.01)
    age = c8.number_input("Age", min_value=1, max_value=120, value=35)
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    sample = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin, insulin, bmi, dpf, age]], columns=features)
    prediction = int(model.predict(sample)[0])
    if prediction == 1:
        st.error("Model output: Diabetes (class 1)")
    else:
        st.success("Model output: No Diabetes (class 0)")
    st.caption("This prediction is not a diagnosis. Please consult a qualified healthcare professional for medical questions.")
