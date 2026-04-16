from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from source.router import get_router
from source.choose_route import process_route
from source.rewrite_query_v2 import rewrite_query
from source.add_history import save_history

app = FastAPI(title="RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router_chain = get_router()

class AskRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "RAG API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/ask")
def ask(req: AskRequest):
    try:
        rewrite_question = rewrite_query(req.question)
        print(rewrite_question)
        route = router_chain.invoke({"question": rewrite_question})
        result = process_route(route.datasource, rewrite_question)
        save_history(req.question, result)
        return {
            "question": req.question,
            "answer": result
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"question": req.question, "error": str(e)}

# @app.post("/ask")
# async def ask(req: AskRequest):
#     try:
#         return router_chain.invoke({"question": req.question})
#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         return {"error": str(e)}

