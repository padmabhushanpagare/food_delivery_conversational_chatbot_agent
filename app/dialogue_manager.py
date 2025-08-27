from typing import Dict, Any

class DialogueManager:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def handle(self, session_id: str, intent: str, entities: dict, text: str):
        session = self.sessions.setdefault(session_id, {"history": []})
        session["history"].append({"intent": intent, "entities": entities, "text": text})

        if intent == "PlaceOrder":
            return "Sure — tell me the items and delivery address."
        if intent == "TrackOrder":
            if "ORDER_ID" in entities:
                return f"Tracking order {entities['ORDER_ID'][0]} — current status: Out for delivery (example)."
            return "Please share your order id to track."
        if intent == "CancelOrder":
            if "ORDER_ID" in entities:
                return f"Order {entities['ORDER_ID'][0]} cancelled (simulated)."
            return "Please confirm order id to cancel."
        if intent == "ModifyOrder":
            return "What would you like to change in your order?"
        if intent == "Complaint":
            return "Sorry about that. Please describe the issue and we'll escalate."
        return "I didn't get that. Can you rephrase?"
