from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import List
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
from loguru import logger

# Initialize FastAPI
app = FastAPI(title="ClientForge AI", description="Lightweight semantic search API")

# Load HuggingFace model + tokenizer
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

# FAISS index setup
dimension = model.config.hidden_size
index = faiss.IndexFlatL2(dimension)
documents: List[str] = []

# Helper: embed text
def embed(texts: List[str]) -> np.ndarray:
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        embeddings = model(**inputs).last_hidden_state.mean(dim=1)
    return embeddings.cpu().numpy()

# Request schema
class Doc(BaseModel):
    text: str

# Health check
@app.get("/")
def root():
    return {"status": "ok", "message": "ClientForge AI running"}

# Add document
@app.post("/add_doc")
def add_doc(doc: Doc):
    documents.append(doc.text)
    vector = embed([doc.text])
    index.add(vector)
    logger.info(f"Added doc: {doc.text}")
    return {"message": "Document added", "count": len(documents)}

# Search documents
@app.get("/search")
def search(query: str = Query(...)):
    if len(documents) == 0:
        return {"results": [], "message": "No documents indexed"}
    vector = embed([query])
    D, I = index.search(vector, k=min(5, len(documents)))
    results = [documents[i] for i in I[0]]
    return {"query": query, "results": results}

# Daily automation endpoint
@app.post("/run_daily")
def run_daily():
    logger.info("Running daily client hunt...")
    # Placeholder: add your automation logic here
    return {"status": "success", "message": "Daily client hunt executed"}