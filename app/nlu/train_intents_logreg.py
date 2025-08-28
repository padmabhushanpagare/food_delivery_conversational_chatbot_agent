# app/train_intents.py
from nlu.intent_classifier_logreg import IntentClassifier

training_data = [
    ("I want to order food", "PlaceOrder"),
    ("Can I get a pizza?", "PlaceOrder"),
    ("Cancel my order", "CancelOrder"),
    ("I need to change my delivery address", "ModifyOrder"),
    ("Where is my order?", "TrackOrder"),
    ("I have a complaint about my food", "Complaint"),
]

if __name__ == "__main__":
    clf = IntentClassifier()
    clf.train(training_data)
    print("✅ Intent model trained and saved!")
