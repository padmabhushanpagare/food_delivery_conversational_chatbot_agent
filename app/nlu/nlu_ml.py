# app/nlu/nlu_ml.py
import os
import joblib

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # app/nlu
MODEL_DIR = os.path.join(BASE_DIR, "../models")

VEC_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
LOGREG_PATH = os.path.join(MODEL_DIR, "logreg.pkl")
NB_PATH = os.path.join(MODEL_DIR, "naive_bayes.pkl")

# -----------------------------
# Load models
# -----------------------------
vectorizer = joblib.load(VEC_PATH)
logreg = joblib.load(LOGREG_PATH)
nb = joblib.load(NB_PATH)

# -----------------------------
# Predict function
# -----------------------------
def predict_intent(text, model="logreg"):
    """
    text: string input
    model: "logreg" or "nb"
    returns: intent, confidence
    """
    X_vec = vectorizer.transform([text])

    if model == "logreg":
        clf = logreg
    elif model == "nb":
        clf = nb
    else:
        raise ValueError("Model must be 'logreg' or 'nb'")

    intent = clf.predict(X_vec)[0]
    # probability/confidence
    if hasattr(clf, "predict_proba"):
        score = clf.predict_proba(X_vec).max()
    else:
        score = 1.0

    return intent, float(score)

# -----------------------------
# Optional: test run
# -----------------------------
if __name__ == "__main__":
    sample_texts = [
        "I want to order pizza",
        "Cancel my order 54321",
        "Track order 12345",
        "Add extra cheese"
    ]
    for t in sample_texts:
        intent, score = predict_intent(t, model="logreg")
        print(f"Text: {t}\n -> Intent: {intent}, Score: {score:.2f}\n")
