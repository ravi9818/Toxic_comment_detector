import streamlit as st
import pandas as pd
import pickle
from tensorflow.keras.models import load_model
from utils import preprocess_text

# Load model
model = load_model("toxicity_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Prediction function
def predict_toxicity(text):
    padded = preprocess_text(text, tokenizer)
    score = model.predict(padded)[0][0]
    return score

# App config
st.set_page_config(page_title="Toxic Comment Detector", layout="wide")

st.title("💬 Toxic Comment Detection")
st.write("AI-powered moderation system")

# Sidebar menu
menu = st.sidebar.selectbox(
    "Menu",
    ["Single Comment", "Bulk Prediction"]
)

# ---------------- Single Comment ----------------
if menu == "Single Comment":
    comment = st.text_area("Enter a comment")

    if st.button("Analyze"):
        if comment.strip() != "":
            score = predict_toxicity(comment)

            st.subheader("Prediction Result")

            if score > 0.5:
                st.error(f"Toxic Comment ⚠️ | Score: {score:.2f}")
            else:
                st.success(f"Safe Comment ✅ | Score: {score:.2f}")

# ---------------- Bulk Prediction ----------------
if menu == "Bulk Prediction":

    file = st.file_uploader("Upload CSV file", type=["csv"])

    if file:
        df = pd.read_csv(file)

        if "comment_text" not in df.columns:
            st.error("CSV must contain column 'comment_text'")
        else:
            st.write("Processing comments...")

            df["toxicity_score"] = df["comment_text"].apply(predict_toxicity)
            df["prediction"] = df["toxicity_score"].apply(
                lambda x: "Toxic" if x > 0.5 else "Safe"
            )

            st.dataframe(df.head())

            st.download_button(
                "Download Result",
                df.to_csv(index=False),
                file_name="results.csv"
            )

st.write("---")
st.caption("Deep Learning Toxicity Detector")
