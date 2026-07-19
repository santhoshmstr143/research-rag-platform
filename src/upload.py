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

    db = SessionLocal()

    session = db.query(Session).filter(
        Session.session_id == session_id
    ).first()

    if session is None:

        session = Session(
            session_id=session_id
        )

        db.add(session)

        db.commit()
    
    paper = Paper(
        session_id=session_id,
        paper_name=filename
    )

    db.add(paper)

    db.commit()

    db.refresh(paper)
    
    text = extract_text(filename)

    chunks = create_chunks(text)
    
    for idx, chunk in enumerate(chunks):

        db_chunk = Chunk(
            paper_id=paper.id,
            chunk_index=idx + 1,
            chunk_text=chunk
        )

        db.add(db_chunk)

    db.commit()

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
    
    db.close()