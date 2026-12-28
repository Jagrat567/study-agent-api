from fastapi import FastAPI
from pydantic import BaseModel
from agent import run_agent
from google.genai import errors
from fastapi import HTTPException
import time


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

    start = time.time()

    try:
        answer = run_agent(q.text)
    except errors.APIError as e:
        print(f"ERROR: {e}", flush=True)
        raise HTTPException(status_code=503, detail="AI service is busy, try again")
    finally:
        print(f"TIME: {time.time() - start:.2f} seconds", flush=True)

    return {"answer": answer}