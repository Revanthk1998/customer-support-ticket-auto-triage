from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Customer Support Ticket Classifier")

model = joblib.load("model/ticket_model.pkl")

class TicketRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    predicted_category: str

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict", response_model=PredictionResponse)
def predict_ticket(ticket: TicketRequest):
    prediction = model.predict([ticket.text])[0]
    return {"predicted_category": prediction}
