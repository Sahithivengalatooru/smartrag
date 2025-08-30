import os
from fastapi import FastAPI, Request, HTTPException
from dotenv import load_dotenv
from app.rag import get_qa_chain, load_faiss_index

load_dotenv()
app = FastAPI()
retriever = load_faiss_index()
qa_chain = get_qa_chain(retriever)

@app.get("/")
async def root():
    return {"message": "SmartRAG API is running. Use POST /ask to query."}

@app.post("/ask")
async def ask(request: Request):
    try:
        body = await request.json()
        question = body.get("question")
        if not question:
            raise HTTPException(status_code=400, detail="Question is required")
        result = qa_chain({"query": question})
        answer = result.get("result", "No answer found.")
        sources = [getattr(doc, "metadata", {}) for doc in result.get("source_documents", [])]
        return {"answer": answer, "sources": sources}
    except Exception as e:
        return {"error": str(e)}
