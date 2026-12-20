
import json
import logging
from pathlib import Path

import numpy as np

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.config import VECTOR_DIR, GOOGLE_API_KEY, TOP_K, validate_config

logger = logging.getLogger(__name__)

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an assistant answering questions about the "
        "Invest Telangana Global Summit 2026 report. "
        "Use only the supplied context. If the answer is not present, "
        "say you cannot find it in the report. "
        "Do not invent figures, dates, names, or commitments. "
        "Cite page numbers using [Page N]."
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])


def load_vectorstore():
    validate_config()

    vector_file = Path(VECTOR_DIR) / "embeddings.npy"
    document_file = Path(VECTOR_DIR) / "documents.json"

    if not vector_file.exists() or not document_file.exists():
        raise FileNotFoundError(
            f"Vector database not found at {VECTOR_DIR}. "
            "Run python -m src.ingest first."
        )

    vectors = np.load(vector_file, allow_pickle=False)

    with open(document_file, "r", encoding="utf-8") as file:
        records = json.load(file)

    if len(records) != len(vectors) or not records:
        raise ValueError("Vector database is empty or inconsistent.")

    docs = [
        Document(
            page_content=item["text"],
            metadata=item["metadata"]
        )
        for item in records
    ]

    return {
        "vectors": vectors,
        "documents": docs,
        "embeddings": GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        ),
    }


def build_rag_chain(vectorstore):

    vectors = vectorstore["vectors"]
    docs = vectorstore["documents"]
    embeddings = vectorstore["embeddings"]

    if not docs:
        raise ValueError("No documents found.")

    keyword = BM25Retriever.from_documents(docs)
    keyword.k = TOP_K

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        google_api_key=GOOGLE_API_KEY,
        timeout=60,
        max_retries=2,
    )

    def answer(payload):

        question = payload["question"].strip()

        if not question:
            raise ValueError("Please enter a question.")

        # Semantic search using NumPy cosine similarity
        query_vector = np.asarray(
            embeddings.embed_query(question),
            dtype=np.float32
        )

        query_norm = np.linalg.norm(query_vector)
        vector_norms = np.linalg.norm(vectors, axis=1)

        if query_norm == 0:
            raise ValueError("Query embedding is empty.")

        similarities = np.dot(vectors, query_vector) / (
            np.maximum(vector_norms, 1e-12) * query_norm
        )

        semantic_indices = np.argsort(similarities)[::-1][:TOP_K]

        semantic_docs = [docs[int(i)] for i in semantic_indices]

        # BM25 keyword search
        keyword_docs = keyword.invoke(question)

        # Hybrid retrieval using reciprocal rank fusion
        scores = {}
        doc_lookup = {}

        for result_list in [semantic_docs, keyword_docs]:

            for rank, doc in enumerate(result_list, start=1):

                key = (
                    doc.metadata.get("page", 0),
                    doc.page_content
                )

                scores[key] = scores.get(key, 0) + 1 / (60 + rank)
                doc_lookup[key] = doc

        ranked_keys = sorted(
            scores,
            key=scores.get,
            reverse=True
        )[:TOP_K]

        retrieved = [doc_lookup[key] for key in ranked_keys]

        if not retrieved:
            return {
                "answer": "I could not find relevant information in the report.",
                "sources": []
            }

        context_parts = []
        source_rows = []
        seen = set()

        for doc in retrieved:

            page = int(doc.metadata.get("page", 0)) + 1

            context_parts.append(
                f"[Page {page}]\n{doc.page_content}"
            )

            key = (page, doc.page_content[:100])

            if key not in seen:
                seen.add(key)

                source_rows.append({
                    "page": page,
                    "preview": " ".join(
                        doc.page_content.split()
                    )[:260]
                })

        context = "\n\n---\n\n".join(context_parts)

        response = (PROMPT | llm | StrOutputParser()).invoke({
            "context": context,
            "question": question
        })

        return {
            "answer": response,
            "sources": source_rows
        }

    return answer
