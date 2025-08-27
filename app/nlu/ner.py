import spacy
from spacy.lang.en import English
import re

# Load small model, will auto-download if needed
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = English()  # fallback: rule-based tokenizer


class NERExtractor:
    def __init__(self):
        self.nlp = nlp

    def extract(self, text: str):
        doc = self.nlp(text)
        entities = {}

        # spaCy entities
        for ent in getattr(doc, "ents", []):
            entities[ent.label_] = entities.get(ent.label_, []) + [ent.text]

        # Rule-based: order id
        order_ids = re.findall(r"\b(?:order\s*[:#]?\s*)?(\d{3,10})\b", text, flags=re.I)
        if order_ids:
            entities["ORDER_ID"] = order_ids

        # Dummy rule-based examples
        if "pizza" in text.lower():
            entities["FOOD_ITEM"] = ["pizza"]
        if "2" in text:
            entities["QUANTITY"] = ["2"]

        return entities


if __name__ == "__main__":
    from pprint import pprint

    ner = NERExtractor()

    print("\n=== NER Extractor ===")
    print("Type a message and I'll extract entities.")
    print("Type 'exit' to quit.\n")

    while True:
        text = input("You: ")
        if text.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        entities = ner.extract(text)
        pprint(entities)
        print()
