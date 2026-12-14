from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from ai_core import answer_uit_question


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str
    history: List[HistoryMessage] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    history = [
        {
            "role": message.role,
            "content": message.content
        }
        for message in request.history
    ]

    answer = answer_uit_question(
        request.query,
        chat_history=history,
        return_debug=False
    )

    return {
        "reply": answer
    }