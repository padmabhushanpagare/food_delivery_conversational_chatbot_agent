# app/nlu/intent_classifier.py
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

class IntentClassifier:
    def __init__(self, model_type="logreg"):
        self.vectorizer = CountVectorizer()
        self.model_type = model_type
        if model_type == "logreg":
            self.model = LogisticRegression(max_iter=200)
        elif model_type == "nb":
            self.model = MultinomialNB()
        else:
            raise ValueError("model_type must be 'logreg' or 'nb'")

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def predict(self, text):
        X = self.vectorizer.transform([text])
        return self.model.predict(X)[0]

    def save(self, path="intent_model.pkl"):
        joblib.dump((self.vectorizer, self.model, self.model_type), path)

    def load(self, path="intent_model.pkl"):
        self.vectorizer, self.model, self.model_type = joblib.load(path)
