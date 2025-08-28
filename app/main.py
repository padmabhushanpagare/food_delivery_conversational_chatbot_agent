# app/main.py
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from nlu.nlu_ml import predict_intent
from nlu.ner import NERExtractor
from dialogue_manager import DialogueManager

app = FastAPI(title="Food Delivery Assistant (ML Intents)", version="1.0")

# Instantiate NER and DialogueManager
ner = NERExtractor()
dialogue = DialogueManager()

# -----------------------------
# Request Models
# -----------------------------
class QueryInput(BaseModel):
    text: str
    session_id: str = "default"

# -----------------------------
# Root endpoint
# -----------------------------
@app.get("/")
def root():
    return {"message": "Food Delivery Assistant API (ML) is running 🚀"}

# -----------------------------
# Main chat endpoint
# -----------------------------
@app.post("/v1/query")
def query_endpoint(q: QueryInput, model: str = Query(default="logreg", regex="^(logreg|nb)$")):
    text = q.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text required")

    # --- Predict intent using ML ---
    intent, score = predict_intent(text, model=model)

    # --- Extract entities ---
    entities = ner.extract_entities(text)

    # --- Get dialogue response ---
    response = dialogue.handle(session_id=q.session_id, intent=intent, entities=entities, text=text)

    return {
        "intent": intent,
        "score": score,
        "entities": entities,
        "response": response
    }

# -----------------------------
# Session reset
# -----------------------------
@app.post("/v1/reset/{session_id}")
def reset_session(session_id: str):
    dialogue.reset(session_id)
    return {"message": f"Session {session_id} reset"}

# -----------------------------
# Run app
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=["app/"])

