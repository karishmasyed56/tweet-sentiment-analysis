# model.py

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download("stopwords")

# ============================
# 1. LOAD YOUR DATASET
# ============================
data = pd.read_csv("twitter.csv")

# Rename properly
data = data.rename(columns={
    "tweet": "text",
    "label": "label"
})

# ============================
# 2. CLEANING FUNCTION
# ============================
stop_words = stopwords.words("english")

def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = text.lower()
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

data["clean_text"] = data["text"].apply(clean_text)

# ============================
# 3. FEATURE EXTRACTION
# ============================
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vectorizer.fit_transform(data["clean_text"])
y = data["label"]

# ============================
# 4. TRAIN / TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================
# 5. TRAIN MODEL
# ============================
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ============================
# 6. RULE-BASED SENTIMENT WORDS
# ============================
positive_words = {
    "love","happy","great","excellent","awesome","amazing",
    "inspiring","enjoyed","perfect","optimistic","fantastic",
    "wonderful","nice","brilliant","satisfied"
}

negative_words = {
    "hate","bad","worst","terrible","awful","angry",
    "sad","upset","depressed","unhappy","frustrated",
    "crashing","confusing","disappointed","poor","broken",
    "annoyed"
}
# ============================
# 7. FINAL PREDICTION FUNCTION
# ============================
def predict_sentiment(text):
    cleaned = clean_text(text)
    words = set(cleaned.split())

    # Strong emotional rules
    if words & positive_words:
        return "positive"
    if words & negative_words:
        return "negative"

    # ML prediction
    vector = vectorizer.transform([cleaned])
    return model.predict(vector)[0]

def predict_sentiments(texts):
    cleaned_texts = texts.fillna("").astype(str).map(clean_text)
    predictions = model.predict(vectorizer.transform(cleaned_texts))
    labels = []

    for cleaned_text, prediction in zip(cleaned_texts, predictions):
        words = set(cleaned_text.split())

        if words & positive_words:
            labels.append("positive")
        elif words & negative_words:
            labels.append("negative")
        else:
            labels.append(prediction)

    return labels
