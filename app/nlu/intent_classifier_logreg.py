import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class IntentClassifier:
    def __init__(self, model_path="intent_model.pkl"):
        self.model_path = model_path
        self.vectorizer = None
        self.classifier = None

    def train(self, training_data):
        """
        training_data: list of (text, intent) tuples
        """
        texts, intents = zip(*training_data)
        self.vectorizer = TfidfVectorizer()
        X = self.vectorizer.fit_transform(texts)
        self.classifier = LogisticRegression(max_iter=200)
        self.classifier.fit(X, intents)

        with open(self.model_path, "wb") as f:
            pickle.dump((self.vectorizer, self.classifier), f)

    def load(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError("No trained model found. Run train() first.")
        with open(self.model_path, "rb") as f:
            self.vectorizer, self.classifier = pickle.load(f)

    def predict(self, text):
        X = self.vectorizer.transform([text])
        intent = self.classifier.predict(X)[0]
        return intent
