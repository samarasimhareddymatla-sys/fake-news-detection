import time
import re
import string
import os
from time import perf_counter

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def load_data(max_rows=None):
    base = os.path.dirname(__file__)
    fake_path = os.path.join(base, "Fake.csv")
    true_path = os.path.join(base, "True.csv")
    try:
        fake = pd.read_csv(fake_path, engine="c")
        true = pd.read_csv(true_path, engine="c")
    except Exception:
        fake = pd.read_csv(fake_path, engine="python", on_bad_lines="skip")
        true = pd.read_csv(true_path, engine="python", on_bad_lines="skip")

    fake["label"] = 0
    true["label"] = 1

    df = pd.concat([fake, true], ignore_index=True)
    df = df[["text", "label"]]

    # Vectorized cleaning
    df["text"] = df["text"].astype(str).str.lower()
    df["text"] = df["text"].str.replace(r"\[.*?\]", "", regex=True)
    df["text"] = df["text"].str.replace(r"https?://\S+|www\.\S+", "", regex=True)
    df["text"] = df["text"].str.replace(r"<.*?>", "", regex=True)
    df["text"] = df["text"].str.replace(r"[%s]" % re.escape(string.punctuation), "", regex=True)
    df["text"] = df["text"].str.replace(r"\n", " ", regex=True)
    df["text"] = df["text"].str.replace(r"\w*\d\w*", "", regex=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if max_rows is not None:
        df = df.iloc[:max_rows]

    return df


def benchmark(n_runs=3, sample_limit=20000):
    print(f"Loading data (limit {sample_limit})...")
    df = load_data(max_rows=sample_limit)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    results = {}

    # HashingVectorizer benchmark
    print("\nBenchmarking HashingVectorizer (stateless)")
    hv_times = []
    n_features = 2 ** 18
    for i in range(n_runs):
        t0 = perf_counter()
        hv = HashingVectorizer(n_features=n_features, alternate_sign=False, stop_words="english", ngram_range=(1, 1))
        X_tr = hv.transform(X_train)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_tr, y_train)
        t1 = perf_counter()
        hv_times.append(t1 - t0)
        print(f"Run {i+1}: {hv_times[-1]:.3f}s")
    results['hashing'] = sum(hv_times) / len(hv_times)
    print(f"Avg hashing time: {results['hashing']:.3f}s")

    # TfidfVectorizer benchmark
    print("\nBenchmarking TfidfVectorizer (fit + transform)")
    tv_times = []
    for i in range(n_runs):
        t0 = perf_counter()
        tv = TfidfVectorizer(stop_words="english", max_df=0.7, max_features=20000, ngram_range=(1, 1))
        X_tr = tv.fit_transform(X_train)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_tr, y_train)
        t1 = perf_counter()
        tv_times.append(t1 - t0)
        print(f"Run {i+1}: {tv_times[-1]:.3f}s")
    results['tfidf'] = sum(tv_times) / len(tv_times)
    print(f"Avg tfidf time: {results['tfidf']:.3f}s")

    print("\nSummary (average over runs):")
    print(f"HashingVectorizer avg: {results['hashing']:.3f}s")
    print(f"TfidfVectorizer avg:   {results['tfidf']:.3f}s")


if __name__ == '__main__':
    benchmark(n_runs=3, sample_limit=20000)
