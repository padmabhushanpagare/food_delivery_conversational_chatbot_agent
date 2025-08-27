from pathlib import Path
from joblib import load

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "intent_model.joblib"

class IntentPredictor:
    def __init__(self):
        try:
            self.pipeline = load(MODEL_PATH)
        except Exception as e:
            raise RuntimeError(f"Model not found. Run train_intent.py first. Details: {e}")

    def predict(self, text):
        probs = self.pipeline.predict_proba([text])[0]
        idx = probs.argmax()
        tag = self.pipeline.classes_[idx]
        score = probs[idx]
        return tag, float(score)

if __name__ == "__main__":
    predictor = IntentPredictor()

    print("\n=== Intent Predictor ===")
    print("Type a message and I'll predict the intent.")
    print("Type 'exit' to quit.\n")

    while True:
        text = input("You: ")
        if text.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        intent, conf = predictor.predict(text)
        print(f" → Intent: {intent} (Confidence: {conf:.2f})\n")
