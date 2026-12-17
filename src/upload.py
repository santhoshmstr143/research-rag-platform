import os
import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

from src.extract import extract_text
from src.chunk import create_chunks
from src.database import SessionLocal
from src.db_models import Session
from src.db_models import Paper
from src.db_models import Chunk

INDEX_DIR = "indexes"
model = SentenceTransformer("all-MiniLM-L6-v2")


def index_single_pdf(filename, session_id):

    text = extract_text(filename)

    chunks = create_chunks(text)

    if len(chunks) == 0:
        raise ValueError(
            "No text could be extracted from this PDF (is it scanned?)"
        )

    db = SessionLocal()

    try:
        save_to_db(db, filename, session_id, chunks)
    finally:
        db.close()

    add_to_index(filename, chunks)


def save_to_db(db, filename, session_id, chunks):

    session = db.query(Session).filter(
        Session.session_id == session_id
    ).first()

    if session is None:

        db.add(Session(session_id=session_id))
        db.flush()

    paper = Paper(
        session_id=session_id,
        paper_name=filename
    )

    db.add(paper)
    db.flush()

    for idx, chunk in enumerate(chunks):

        db.add(
            Chunk(
                paper_id=paper.id,
                chunk_index=idx + 1,
                chunk_text=chunk
            )
        )

    db.commit()


def add_to_index(filename, chunks):

    with open(
        os.path.join(INDEX_DIR, "chunks.json"),
        "r",
        encoding="utf-8"
    ) as f:

        all_chunks = json.load(f)


    if len(all_chunks) == 0:
        paper_id = 1
    else:
        paper_id = max(chunk["paper_id"] for chunk in all_chunks) + 1



    new_vectors = model.encode(chunks)

    for idx, chunk in enumerate(chunks):

        all_chunks.append(
            {
                "paper_id": paper_id,
                "paper_name": filename,
                "chunk_id": idx + 1,
                "text": chunk,
            }
        )

    new_vectors = np.array(new_vectors).astype("float32")


    index = faiss.read_index(
        os.path.join(INDEX_DIR, "faiss_index.bin")
    )

    index.add(new_vectors)

    faiss.write_index(
        index,
        os.path.join(INDEX_DIR, "faiss_index.bin")
    )


    with open(
        os.path.join(INDEX_DIR, "chunks.json"),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_chunks,
            f,
            indent=4,
            ensure_ascii=False,
        )

    from src.hybrid_search import load_indexes
    load_indexes()

    print("Added", filename)
    print("New vectors:", len(new_vectors))