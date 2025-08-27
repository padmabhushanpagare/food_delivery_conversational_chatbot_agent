import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from joblib import dump
import numpy as np

BASE = Path(__file__).resolve().parents[1]
INTENTS_FILE = BASE / "nlu" / "intents_sample.json"
MODEL_OUT = BASE / "models" / "intent_model.joblib"
VECT_OUT = BASE / "models" / "vectorizer.joblib"
MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

data = json.loads(open(INTENTS_FILE).read())
X, y = [], []
for it in data["intents"]:
    for p in it["patterns"]:
        X.append(p)
        y.append(it["tag"])

# quick shuffle-split (small dataset)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vec = TfidfVectorizer(ngram_range=(3,5), max_features=5000)
clf = LogisticRegression(max_iter=1000)

pipeline = make_pipeline(vec, clf)
pipeline.fit(X_train, y_train)

acc = pipeline.score(X_test, y_test)
print(f"Validation accuracy: {acc:.3f}")

dump(pipeline, MODEL_OUT)
print(f"Saved model -> {MODEL_OUT}")