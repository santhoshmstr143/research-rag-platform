# Research RAG Platform

A full-stack Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask natural language questions. The system retrieves the most relevant document chunks using Hybrid Search (Semantic Search + BM25), reranks them using a Cross-Encoder, and generates accurate answers using Google Gemini.

---

## Features

* Upload PDF documents dynamically
* Extract text from PDFs using PyMuPDF
* Recursive character chunking (500 chars, 100 overlap)
* Generate sentence embeddings using Sentence Transformers
* Semantic retrieval using FAISS
* Keyword retrieval using BM25
* Hybrid retrieval (FAISS + BM25)
* Cross-Encoder reranking for improved retrieval quality
* Answer generation using Google Gemini 2.5 Flash
* Source citations with document name and chunk number
* Streaming answers (token by token)
* Filter questions by selected papers
* PostgreSQL storage of sessions, papers and chunks
* REST API built with FastAPI
* React frontend for interacting with the system

---

## Tech Stack

### Backend

* Python
* FastAPI
* PyMuPDF
* FAISS
* Sentence Transformers
* Rank-BM25
* Cross Encoder (MS MARCO MiniLM)
* Google Gemini API
* PostgreSQL + SQLAlchemy

### Frontend

* React
* Vite
* Axios
* React Markdown (GFM)
* CSS

---

## Project Structure

```
research-rag-platform/

├── data/                 # PDF documents
├── frontend/             # React frontend
├── indexes/              # FAISS index + chunk metadata
├── output/               # Generated outputs
├── src/
│   ├── api.py            # FastAPI app (entry point)
│   ├── database.py       # PostgreSQL connection
│   ├── db_models.py      # sessions / papers / chunks tables
│   ├── create_tables.py  # creates the DB tables
│   ├── chunk.py
│   ├── extract.py
│   ├── gemini.py
│   ├── hybrid_search.py
│   ├── index_documents.py
│   ├── models.py
│   ├── prompt_builder.py
│   ├── reranker.py
│   ├── upload.py
│   └── ...
│
├── requirements.txt
└── README.md
```

---

## Retrieval Pipeline

```
User Question
       │
       ▼
Sentence Embedding
       │
       ▼
FAISS Semantic Search
       │
       ├──────────────┐
       ▼              │
BM25 Keyword Search   │
       │              │
       └────Merge─────┘
             │
             ▼
Cross Encoder Reranker
             │
             ▼
Top Relevant Chunks
             │
             ▼
Prompt Builder
             │
             ▼
Google Gemini
             │
             ▼
Final Answer + Sources
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Health check |
| GET | `/papers` | List indexed PDF names |
| POST | `/query` | Ask a question, full answer at once |
| POST | `/query/stream` | Ask a question, answer streamed as NDJSON |
| POST | `/upload` | Upload and index a PDF |

### Query

Request body (for `/query` and `/query/stream`):

```json
{
    "question": "What is a process?",
    "papers": ["OSN_L02.pdf"],
    "session_id": "any-string"
}
```

`papers` is optional; leave it empty to search all papers.

`/query` response:

```json
{
    "answer": "...",
    "sources": [{ "paper_name": "OSN_L02.pdf", "chunk_id": 9 }]
}
```

`/query/stream` returns one JSON object per line:

```
{"type": "token",   "content": "A process is"}
{"type": "token",   "content": " a running program."}
{"type": "sources", "content": [{"paper_name": "OSN_L02.pdf", "chunk_id": 7}]}
```

If something fails, a `{"type": "error", "content": "..."}` line is sent instead.

### Upload

Multipart form with `file` (a `.pdf`) and `session_id`. The PDF is saved to `data/`, stored in PostgreSQL, embedded and added to the FAISS index; BM25 is rebuilt so it's searchable right away.

Errors: `400` not a PDF, `409` a PDF with that name is already indexed, `500` indexing failed (for example, a scanned PDF with no extractable text).

---

## Frontend

* Upload PDFs
* Select which papers to search (checkboxes)
* Chat interface with streamed, Markdown-rendered answers
* Source citations under each answer
* Chat history sidebar (click to jump to a question)

---

## Running Locally

### Requirements

* Python 3.10+
* Node.js 18+
* PostgreSQL running locally
* A Google Gemini API key

### 1. Backend setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_gemini_key
DATABASE_URL=postgresql://user:password@localhost:5432/your_db
```

Create the database tables (once):

```bash
python -m src.create_tables
```

### 2. Build the index (only if `indexes/` is missing or you changed `data/` by hand)

```bash
python src/index_documents.py
```

This indexes every PDF in `data/` into `indexes/faiss_index.bin` and `indexes/chunks.json`.

### 3. Start the backend

Run from the project root:

```bash
uvicorn src.api:app --reload
```

* API: http://127.0.0.1:8000
* Swagger UI: http://127.0.0.1:8000/docs

The first start downloads the embedding and reranker models, which takes a minute.

> The frontend expects port **8000**. If another program is already using it, stop that program first.

### 4. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

---

## Helper Scripts

Run these from the project root:

| Command | Purpose |
|---|---|
| `python src/test_db.py` | Check the PostgreSQL connection |
| `python -m src.hybrid_search` | Ask a question from the terminal |
| `python src/bm25_search.py` | Try keyword-only search |
| `python src/search.py` | Try FAISS-only search with Gemini |

---

## Future Improvements

* Conversation memory (follow-up questions)
* Per-session paper lists
* Deleting papers
* User authentication
* Advanced chunking strategies

---

## License

This project is for educational and research purposes.
