from langchain_community.vectorstores import FAISS
from source.config import FAISS_INDEX_PATH, FAISS_PDF_INDEX_PATH
import os
current_dir = os.path.dirname(os.path.abspath(__file__))

storage_path = os.path.join(current_dir, "..", "storage")
print("Number of files in storage:", len(os.listdir(storage_path)))
for item in os.listdir(storage_path):
    item_path = os.path.join(storage_path, item)
    item_type = "📁" if os.path.isdir(item_path) else "📄"
    print(f"  {item_type} {item}")

def load_vectorstore(embeddings):
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs = {"k": 6})
    return retriever

def load_pdf_vectorstore(embeddings):
    pdf_vectorstore = FAISS.load_local(
        FAISS_PDF_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = pdf_vectorstore.as_retriever(search_kwargs = {"k": 4})
    return retriever

#