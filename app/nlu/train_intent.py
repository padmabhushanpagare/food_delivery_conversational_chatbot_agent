# app/nlu/train_intent.py
import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # E:/food delivery assistant ai agent/app/nlu
DATA_PATH = os.path.join(BASE_DIR, "intents_sample.json")  # make sure this exists
MODEL_DIR = os.path.join(BASE_DIR, "../models")  # E:/food delivery assistant ai agent/app/models
os.makedirs(MODEL_DIR, exist_ok=True)  # create folder if it doesn't exist

# -----------------------------
# Load JSON
# -----------------------------
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# -----------------------------
# Flatten patterns into X, y
# -----------------------------
X, y = [], []
for intent in data["intents"]:
    tag = intent["tag"]
    for pattern in intent["patterns"]:
        if isinstance(pattern, str) and pattern.strip():
            X.append(pattern.strip())
            y.append(tag)

print("Number of samples:", len(X))
print("Sample data:", X[:5])

# -----------------------------
# Vectorize
# -----------------------------
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# -----------------------------
# Train models
# -----------------------------
logreg = LogisticRegression(max_iter=500)
logreg.fit(X_vec, y)

nb = MultinomialNB()
nb.fit(X_vec, y)

# -----------------------------
# Save models
# -----------------------------
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))
joblib.dump(logreg, os.path.join(MODEL_DIR, "logreg.pkl"))
joblib.dump(nb, os.path.join(MODEL_DIR, "naive_bayes.pkl"))

print("✅ Models trained and saved at:", MODEL_DIR)
