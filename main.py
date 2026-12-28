from fastapi import FastAPI
from pydantic import BaseModel
from agent import run_agent
from google.genai import errors
from fastapi import HTTPException


app = FastAPI()

@app.get("/")
def home():
    return {"message": "Hello, my API works"}

class Question(BaseModel):
    text: str

@app.post("/ask")
def ask(q: Question):
    if q.text.strip() == "":
        raise HTTPException(status_code=400, detail="Question is empty")

    try:
        return {"answer": run_agent(q.text)}
    except errors.APIError:
        raise HTTPException(status_code=503, detail="AI service is busy, try again")
