
import json
import logging
from pathlib import Path

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import (
    PDF_PATH,
    VECTOR_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    validate_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def ingest():
    validate_config()

    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    logger.info("Loading PDF: %s", PDF_PATH.name)

    pages = PyPDFLoader(str(PDF_PATH)).load()

    if not pages:
        raise ValueError("No pages found in PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks = splitter.split_documents(pages)
    chunks = [doc for doc in chunks if doc.page_content.strip()]

    if not chunks:
        raise ValueError("No readable text found in PDF.")

    logger.info(
        "Loaded %d pages; created %d chunks.",
        len(pages),
        len(chunks)
    )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    texts = [doc.page_content for doc in chunks]

    logger.info("Generating Gemini embeddings...")

    vectors = embeddings.embed_documents(texts)
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    metadata = []

    for doc in chunks:
        metadata.append({
            "page": int(doc.metadata.get("page", 0)),
            "metadata": doc.metadata,
            "text": doc.page_content,
        })

    np.save(VECTOR_DIR / "embeddings.npy", vectors)

    with open(
        VECTOR_DIR / "documents.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    logger.info("Embeddings shape: %s", vectors.shape)
    logger.info("Vector database saved to: %s", VECTOR_DIR)
    logger.info("Ingestion completed successfully!")


if __name__ == "__main__":
    try:
        ingest()
    except Exception as error:
        logger.exception("Ingestion failed: %s", error)
        raise SystemExit(1)
