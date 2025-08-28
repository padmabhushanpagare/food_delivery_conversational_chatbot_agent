# dialogue_manager.py
from collections import defaultdict

class DialogueManager:
    def __init__(self, model_type="logreg"):
        self.model_type = model_type
        self.sessions = defaultdict(dict)
        self.classes = ["PlaceOrder", "TrackOrder", "CancelOrder", "ModifyOrder", "Complaint"]

    def handle(self, session_id: str, intent: str, entities: dict, text: str):
        state = self.sessions[session_id]

        # -----------------------------
        # PlaceOrder flow with NER support
        # -----------------------------
        if intent == "PlaceOrder":
            # Step 1: Ask for food if not captured
            if "food_item" not in state:
                state["food_item"] = entities.get("food_item")
                if not state["food_item"]:
                    self.sessions[session_id] = state
                    return "Sure! What would you like to order?"

            # Step 2: Ask for quantity if not captured
            if "quantity" not in state:
                state["quantity"] = entities.get("quantity")
                if not state["quantity"]:
                    self.sessions[session_id] = state
                    return f"How many {state.get('food_item', 'items')} would you like?"

            # Step 3: Ask for address if not captured
            if "address" not in state:
                state["address"] = entities.get("address")  # in case you add NER for address
                if not state["address"]:
                    state["step"] = 3
                    self.sessions[session_id] = state
                    return "Great! What is the delivery address?"

            # Step 4: Confirm order
            order_summary = f"{state['quantity']} {state['food_item']} to {state['address']}"
            self.sessions[session_id] = {}  # reset session
            return f"Order confirmed: {order_summary}. Thank you!"

        # -----------------------------
        # TrackOrder flow
        # -----------------------------
        elif intent == "TrackOrder":
            order_id = entities.get("ORDER_ID", "unknown")
            return f"Tracking order {order_id}. Your order is on the way!"

        # -----------------------------
        # CancelOrder flow
        # -----------------------------
        elif intent == "CancelOrder":
            order_id = entities.get("ORDER_ID", None)
            if order_id:
                return f"Order {order_id} cancelled successfully."
            else:
                return "Please provide the order ID to cancel."

        # -----------------------------
        # ModifyOrder flow
        # -----------------------------
        elif intent == "ModifyOrder":
            return "Please tell me what changes you want to make to your order."

        # -----------------------------
        # Complaint flow
        # -----------------------------
        elif intent == "Complaint":
            return "Sorry to hear that. Please describe your issue."

        # -----------------------------
        # Fallback
        # -----------------------------
        else:
            return "I'm not sure I understood. Could you rephrase?"

    def reset(self, session_id: str):
        self.sessions[session_id] = {}

    # dummy train/save for ML intents integration
    def train(self, sentences, labels):
        self.classes = list(set(labels))

    def save(self):
        pass
