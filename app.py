

import streamlit as st
import pandas as pd
import re
import string
import os
import joblib
import requests

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection")

@st.cache_data
def load_data():
    try:
        fake = pd.read_csv("Fake.csv", engine="c")
        true = pd.read_csv("True.csv", engine="c")
    except Exception:
        fake = pd.read_csv("Fake.csv", engine="python", on_bad_lines="skip")
        true = pd.read_csv("True.csv", engine="python", on_bad_lines="skip")

    fake["label"] = 0   # Fake
    true["label"] = 1   # Real

    df = pd.concat([fake, true], ignore_index=True)
    df = df[["text", "label"]]

    # Vectorized text cleaning using pandas string operations (much faster than apply)
    df["text"] = df["text"].astype(str).str.lower()
    df["text"] = df["text"].str.replace(r"\[.*?\]", "", regex=True)
    df["text"] = df["text"].str.replace(r"https?://\S+|www\.\S+", "", regex=True)
    df["text"] = df["text"].str.replace(r"<.*?>", "", regex=True)
    df["text"] = df["text"].str.replace(r"[%s]" % re.escape(string.punctuation), "", regex=True)
    df["text"] = df["text"].str.replace(r"\n", " ", regex=True)
    df["text"] = df["text"].str.replace(r"\w*\d\w*", "", regex=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return text

# Provide a sidebar toggle so user can pick HashingVectorizer for faster startup
use_hashing = st.sidebar.checkbox("Use HashingVectorizer (faster startup)", value=True)


@st.cache_resource
def train_model(use_hashing: bool = True):
    # If a saved model exists, load it to avoid retraining
    cache_path = "model_and_vectorizer.joblib"
    if os.path.exists(cache_path):
        try:
            saved = joblib.load(cache_path)
            # Backward compat: saved may contain a direct 'vectorizer'
            if saved.get("vectorizer") is not None:
                return saved["model"], saved["vectorizer"]
            vtype = saved.get("vectorizer_type")
            if vtype == "hashing":
                n_features = saved.get("n_features", 2 ** 18)
                vec = HashingVectorizer(n_features=n_features, alternate_sign=False, stop_words="english", ngram_range=(1, 1))
                return saved["model"], vec
            elif vtype == "tfidf":
                return saved["model"], saved.get("tfidf_vectorizer")
            else:
                return saved.get("model"), saved.get("vectorizer")
        except Exception:
            pass

    # show lightweight progress info in the Streamlit UI
    status = st.empty()
    prog = st.sidebar.progress(0)

    status.text("Loading data...")
    prog.progress(5)
    data = load_data()
    X = data["text"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )
    # Vectorization step
    if use_hashing:
        status.text("Vectorizing with HashingVectorizer (no fit)...")
        prog.progress(30)
        # HashingVectorizer is stateless; choose a reasonable feature size
        n_features = 2 ** 18
        vectorizer = HashingVectorizer(n_features=n_features, alternate_sign=False, stop_words="english", ngram_range=(1, 1))
        X_train_tfidf = vectorizer.transform(X_train)
    else:
        status.text("Fitting TfidfVectorizer...")
        prog.progress(30)
        # Limit max_features to bound memory and speed up vectorization
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            max_features=20000,
            ngram_range=(1, 1)
        )
        X_train_tfidf = vectorizer.fit_transform(X_train)

    status.text("Training model...")
    prog.progress(60)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    status.text("Saving model to disk...")
    prog.progress(85)
    # Persist model + vectorizer metadata for quick restarts
    try:
        if use_hashing:
            joblib.dump({"model": model, "vectorizer_type": "hashing", "n_features": n_features}, cache_path)
        else:
            joblib.dump({"model": model, "vectorizer_type": "tfidf", "tfidf_vectorizer": vectorizer}, cache_path)
    except Exception:
        pass

    prog.progress(100)
    status.text("Ready")

    return model, vectorizer


model, vectorizer = train_model(use_hashing)

NEWS_API_KEY = st.secrets["NEWS_API_KEY"]

def fetch_live_news():
    if not NEWS_API_KEY:
        return None

    url = (
        "https://newsapi.org/v2/top-headlines?"
        "language=en&pageSize=1&apiKey=" + NEWS_API_KEY
    )
    response = requests.get(url)
    data = response.json()

    if data.get("status") == "ok" and data.get("articles"):
        article = data["articles"][0]
        text = article["title"]
        if article["description"]:
            text += ". " + article["description"]
        return text
    return None


st.subheader("📝 Enter News Text")

news_text = st.text_area(
    "Paste news article or headline",
    height=180
)

if st.button("🔍 Detect"):
    if news_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(news_text)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        if prediction == 1:
            st.success(f"✅ REAL News (Confidence: {probability[1]*100:.2f}%)")
        else:
            st.error(f"🚨 FAKE News (Confidence: {probability[0]*100:.2f}%)")

st.markdown("---")
st.subheader("🌐 Real-Time News Detection")

if st.button("📡 Fetch Live News"):
    live_news = fetch_live_news()

    if live_news:
        st.text_area("Live News Article", live_news, height=150)

        cleaned = clean_text(live_news)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        if prediction == 1:
            st.success(f"✅ Predicted REAL (Confidence: {probability[1]*100:.2f}%)")
        else:
            st.error(f"🚨 Predicted FAKE (Confidence: {probability[0]*100:.2f}%)")
    else:
        st.warning("Unable to fetch live news.")

st.markdown("---")
st.info(
    "⚠️ Disclaimer: This system predicts news authenticity based on historical patterns "
    "and should not be considered a fact-checking authority."
)
