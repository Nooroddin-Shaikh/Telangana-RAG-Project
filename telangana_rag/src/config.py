import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
VECTOR_DIR = ROOT_DIR / "vectorstore"
PDF_PATH = DATA_DIR / "Invest Telangana Global Summit 2026 Report.pdf"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def validate_config():
    if not GOOGLE_API_KEY:
        raise EnvironmentError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("Invalid chunk settings: require size > overlap >= 0.")
