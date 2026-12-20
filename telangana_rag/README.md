# Invest Telangana Global Summit 2026 — Hybrid RAG

A modular Retrieval-Augmented Generation application built with LangChain, Google Gemini, FAISS, BM25, and Streamlit.

## 1. Requirements

- Python 3.10–3.12 recommended
- Google AI Studio API key
- Internet access for downloading the PDF and calling Gemini

## 2. Setup (Windows PowerShell)

```powershell
# Open this project folder first
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run this for the current terminal only:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

# Create your local environment file and edit it
Copy-Item .env.example .env
notepad .env
```

Add your real Google API key to `.env`. Never commit or share this file.

## 3. Download the reference PDF

```powershell
python download_report.py
```

The PDF is downloaded into `data/`. The source repository is:
https://github.com/list-tuple/Dec2026_Internship

If automatic download is unavailable, download `Invest Telangana Global Summit 2026 Report.pdf` manually from the repository and place it in the `data` folder with the exact filename.

## 4. Run ingestion

```powershell
python -m src.ingest
```

This pipeline:
1. Loads each page with `PyPDFLoader`.
2. Splits text into fixed-size chunks (default 1,000 characters, 150 overlap).
3. Creates Gemini embeddings.
4. Stores vectors and page metadata in a local FAISS index.

Change `CHUNK_SIZE`, `CHUNK_OVERLAP` in `.env` if needed, then rerun ingestion.

## 5. Start Streamlit

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## 6. Hybrid retrieval design

- **Semantic:** FAISS vector similarity search retrieves conceptually related chunks.
- **Keyword:** BM25 retrieves chunks matching important terms, names, and exact phrases.
- **Ensemble:** LangChain `EnsembleRetriever` combines both result lists with reciprocal-rank fusion (equal weights by default).
- **Generation:** Gemini receives the question and retrieved page text. The prompt instructs it to use only that context and admit when the report does not contain the answer.

## 7. Example questions

- What are the key investment sectors discussed in the report?
- What are the major announcements from the summit?
- Which companies or organisations are mentioned?
- What does the report say about employment generation?
- Summarise the summit's outcomes with supporting page references.

## 8. Security and reliability

- API keys are loaded from `.env`; do not hardcode credentials.
- `.env`, local data, and generated vector indexes are excluded from Git.
- The app validates required configuration and index existence.
- Network calls use timeouts/retries where supported.
- Empty PDF extraction, missing files, missing index, and model errors are handled with readable messages.
- FAISS deserialization is enabled only for the locally generated index. Never load an untrusted FAISS index.
- The model is instructed not to invent information; verify important answers against cited PDF pages.

## 9. Project structure

```text
telangana_rag/
├── app.py
├── download_report.py
├── requirements.txt
├── .env.example
├── README.md
├── data/
├── vectorstore/
└── src/
    ├── __init__.py
    ├── config.py
    ├── ingest.py
    └── rag_pipeline.py
```

## Troubleshooting

- `GOOGLE_API_KEY is missing`: update `.env`, ensure it is in the project root.
- `PDF not found`: run `python download_report.py` or place the PDF in `data/`.
- `FAISS index not found`: run `python -m src.ingest` before Streamlit.
- API quota/model errors: check Google AI Studio key, quota, model availability, and network access.
- If the PDF is scanned and contains no selectable text, OCR is required before chunking.
