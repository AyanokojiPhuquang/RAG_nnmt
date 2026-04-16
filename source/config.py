from pathlib import Path
from dotenv import load_dotenv
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(os.path.join(current_dir, ".env"))

# Các thư mục chính
SRC_DIR = BASE_DIR / "source"
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
HISTORY_DIR = STORAGE_DIR / "chat_history.json"

# ===== FAISS =====
FAISS_INDEX_PATH = STORAGE_DIR / "faiss_index_ver_2"
FAISS_PDF_INDEX_PATH = STORAGE_DIR / "faiss_pdf"

# ===== Metadata / mô tả =====
DATA_DESCRIPTION_PATH = STORAGE_DIR / "data_description.md"

# ===== Embedding model =====
VN_EMBEDDING_MODEL_PATH = str(STORAGE_DIR / "embedding_model")

# ===== API Keys =====
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENAI_API_KEY:
    print("⚠️  OPENAI_API_KEY chưa được set trong .env")
