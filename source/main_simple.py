from fastapi import FastAPI

app = FastAPI(title="RAG API - Simple")

@app.get("/")
def root():
    return {"message": "RAG API is running - simple version"}

@app.get("/health")
def health():
    return {"status": "healthy"}