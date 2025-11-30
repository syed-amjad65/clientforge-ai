from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
from loguru import logger

# Create FastAPI app
app = FastAPI()

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Example documents
docs = [
    "ClientForge AI automates freelance proposal delivery",
    "Analytics integration improves conversion tracking",
    "FAISS enables fast semantic search"
]

# Build FAISS index
embeddings = model.encode(docs)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Path for saving index
INDEX_PATH = "data/clientforge.index"
os.makedirs("data", exist_ok=True)

# Load index if exists, otherwise save initial one
if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
else:
    faiss.write_index(index, INDEX_PATH)

# Input model for adding docs
class DocInput(BaseModel):
    text: str

# Home endpoint
@app.get("/")
def home():
    return {"message": "ClientForge AI backend is running!"}

# Search endpoint
@app.get("/search")
def search(query: str):
    query_vec = model.encode([query])
    D, I = index.search(np.array(query_vec), k=3)
    results = [docs[i] for i in I[0]]
    return {"query": query, "results": results}

# Add document endpoint
@app.post("/add_doc")
def add_doc(doc: DocInput):
    if doc.text in docs:
        return {"message": "Document already exists", "doc": doc.text}
    embedding = model.encode([doc.text])
    index.add(np.array(embedding))
    docs.append(doc.text)
    faiss.write_index(index, INDEX_PATH)
    logger.info(f"Added doc: {doc.text}")
    return {"message": "Document added", "doc": doc.text}

# Daily task endpoint: your "client hunt" job
@app.post("/run_daily")
def run_daily():
    logger.info("Daily client hunt started")
    keywords = ["freelance", "analytics", "tracking", "proposal", "FAISS"]
    results = []
    for kw in keywords:
        qv = model.encode([kw])
        D, I = index.search(np.array(qv), k=3)
        found = [docs[i] for i in I[0]]
        results.append({"kw": kw, "hits": found})
    logger.info("Daily client hunt completed")
    return {"status": "ok", "runs": results}
