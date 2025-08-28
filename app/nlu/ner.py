# nlu/ner.py
import re
import spacy
from spacy.lang.en import English

# load small model, auto-download if needed
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = English()  # fallback

class NERExtractor:
    def __init__(self):
        self.nlp = nlp

    def extract_entities(self, text: str):
        entities = {}

        # --- Food items (simple keyword rules) ---
        foods = ["pizza", "burger", "samosa", "pasta", "biryani"]
        for food in foods:
            if food in text.lower():
                entities["food_item"] = food
                break

        # --- Quantity detection ---
        qty_match = re.search(r"\b(\d+)\b", text)
        if qty_match:
            entities["quantity"] = qty_match.group(1)

        # --- Order ID detection ---
        order_match = re.search(r"(?:order\s*[:#]?\s*)(\d{3,10})", text, re.I)
        if order_match:
            entities["ORDER_ID"] = order_match.group(1)

        # --- Address detection (simple regex: looks for 'to' or 'at' + text) ---
        addr_match = re.search(r"(?:to|at)\s+(.+)", text, re.I)
        if addr_match:
            entities["address"] = addr_match.group(1).strip()

        # --- Named Entity Recognition fallback ---
        doc = self.nlp(text)
        for ent in getattr(doc, "ents", []):
            entities[ent.label_] = entities.get(ent.label_, []) + [ent.text]

        return entities
