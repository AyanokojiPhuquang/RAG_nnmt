from source.config import VN_EMBEDDING_MODEL_PATH
from langchain_huggingface import HuggingFaceEmbeddings

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=VN_EMBEDDING_MODEL_PATH,
        model_kwargs={"device": "cpu"}  # hoặc "cuda"
    )