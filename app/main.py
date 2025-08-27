from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from nlu.predict_intent import IntentPredictor
from nlu.ner import NERExtractor
from dialogue_manager import DialogueManager

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(title="Delivery Conversational Assistant", version="1.0")


predictor = IntentPredictor()         # loads saved intent model
ner = NERExtractor()                  # instantiate NER
dialogue = DialogueManager()

class Query(BaseModel):
    text: str
    session_id: str = "default"

class TrainData(BaseModel):
    sentences: list[str]
    labels: list[str]

# -----------------------------
# Request/Response Models
# -----------------------------
class OrderRequest(BaseModel):
    customer_name: str
    items: list[str]
    address: str


class TimePredictionRequest(BaseModel):
    distance_km: float
    traffic: str  # e.g., "low", "medium", "high"


class RecommendationRequest(BaseModel):
    cuisine: str


# -----------------------------
# Routes
# -----------------------------

@app.get("/")
def root():
    return {"message": "Food Delivery Assistant API is running! "}


@app.post("/order")
def place_order(order: OrderRequest):
    return {
        "status": "success",
        "message": f"Order placed for {order.customer_name}",
        "items": order.items,
        "delivery_address": order.address
    }


@app.post("/predict_time")
def predict_delivery_time(request: TimePredictionRequest):
    # Simple mock logic
    base_time = request.distance_km * 5
    if request.traffic == "high":
        base_time *= 1.5
    elif request.traffic == "medium":
        base_time *= 1.2

    return {
        "estimated_time_min": round(base_time, 2),
        "traffic": request.traffic
    }


@app.post("/recommend")
def recommend_food(request: RecommendationRequest):
    # Mock recommendations
    sample_recs = {
        "indian": ["Butter Chicken", "Paneer Tikka", "Biryani"],
        "italian": ["Pizza Margherita", "Pasta Alfredo", "Lasagna"],
        "chinese": ["Fried Rice", "Spring Rolls", "Kung Pao Chicken"]
    }
    return {
        "recommended_items": sample_recs.get(request.cuisine.lower(), ["No recommendations found"])
    }




@app.post("/v1/query")
def query(q: Query):
    text = q.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text required")
    intent, score = predictor.predict(text)
    entities = ner.extract_entities(text)
    response = dialogue.handle(session_id=q.session_id, intent=intent, entities=entities, text=text)
    return {"intent": intent, "score": float(score), "entities": entities, "response": response}

@app.post("/v1/train")
def train(data: TrainData):
    if not data.sentences or not data.labels or len(data.sentences) != len(data.labels):
        raise HTTPException(status_code=400, detail="sentences and labels must be same length")
    predictor.train(data.sentences, data.labels)
    predictor.save()
    return {"message": "Model retrained successfully", "classes": predictor.classes}

@app.get("/v1/intents")
def intents():
    return {"intents": predictor.classes}

@app.get("/v1/entities")
def entities(text: str):
    return {"text": text, "entities": ner.extract_entities(text)}

@app.post("/v1/reset/{session_id}")
def reset(session_id: str):
    dialogue.reset(session_id)
    return {"message": f"Session {session_id} reset"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
