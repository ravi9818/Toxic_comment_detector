💬 Comment Toxicity Detection App

Deep Learning + Streamlit Web Application

An AI-powered web application that detects **toxic and harmful comments** in real time using a Deep Learning model and provides an interactive moderation interface built with Streamlit.

This system helps online platforms maintain healthy discussions by automatically identifying offensive or abusive text.

---

🚀 Project Overview

Online communities often face issues with toxic comments, hate speech, and abusive language.

This project builds a **Deep Learning-based NLP model** that predicts whether a comment is toxic and provides:

✅ Real-time comment moderation
✅ Bulk CSV moderation
✅ Interactive Streamlit dashboard
✅ Downloadable prediction results

---

🛠 Tech Stack

* Python
* Deep Learning (LSTM)
* NLP Processing
* TensorFlow / Keras
* Streamlit
* Pandas & Scikit-learn

---

📂 Project Structure

```
toxicity_detection/
│
├── app.py                # Streamlit application
├── train_model.py        # Model training script
├── utils.py              # Text preprocessing
├── dataset.csv           # Dataset
├── tokenizer.pkl         # Saved tokenizer
├── toxicity_model.h5     # Saved model
└── requirements.txt
```

---

⚙️ Installation Guide

Step 1 — Clone Repository

```bash
git clone <repo-link>
cd toxicity_detection
```

Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

Step 3 — Train Model

```bash
python train_model.py
```

Step 4 — Run Application

```bash
streamlit run app.py
```

Open browser:

```
http://localhost:8501
```

---

🧠 Model Workflow

1. Dataset loading
2. Text cleaning & preprocessing
3. Tokenization & padding
4. LSTM Deep Learning training
5. Model evaluation
6. Model deployment via Streamlit

---

🖥 Application Features

🔍 Single Comment Prediction

Enter any comment and instantly get toxicity results.

📁 Bulk CSV Moderation

Upload a CSV file and classify multiple comments at once.

📊 Confidence Score

Displays prediction probability.

📥 Download Results

Download predictions for reporting.

---

📈 Business Use Cases

* Social media moderation
* Online forums & communities
* Brand safety filtering
* Educational platform moderation
* News website comment filtering

---

🧪 Example Inputs

| Comment         | Prediction |
| --------------- | ---------- |
| You are amazing | Safe       |
| Shut up idiot   | Toxic      |

---

🚀 Future Improvements

* Transformer/BERT models
* Admin dashboard
* Toxic word highlighting
* User moderation analytics
* REST API deployment

---

📌 Resume Description

Built a Deep Learning-based comment toxicity detection system deployed using Streamlit for real-time moderation and bulk comment analysis.

---

👨‍💻 Author

Ravi Sharma


⭐ Tip

If this project helps you, consider giving it a ⭐ on GitHub!


