import os
import hashlib
from datetime import datetime
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
import duckdb
import chromadb
from google import genai
from google.genai import types

client = genai.Client()

PDF_PATH = "data/irctc_cancellation_policy.pdf"
DB_DIR = "db"
DUCKDB_PATH = os.path.join(DB_DIR, "metadata.duckdb")
CHROMA_PATH = os.path.join(DB_DIR, "chroma")
EMBED_MODEL = "gemini-embedding-001"

def get_file_hash(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def get_embeddings(texts: list[str]) -> list[list[float]]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
    )
    return [e.values for e in response.embeddings]

def run_ingestion():
    os.makedirs(DB_DIR, exist_ok=True)
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"Place your PDF at {PDF_PATH} first.")

    file_hash = get_file_hash(PDF_PATH)
    file_name = os.path.basename(PDF_PATH)

    # 1. DuckDB Idempotency Check
    con = duckdb.connect(DUCKDB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS ingestion_logs (
            file_name VARCHAR,
            file_hash VARCHAR PRIMARY KEY,
            chunk_count INTEGER,
            ingested_at TIMESTAMP
        )
    """)
    existing = con.execute(
        "SELECT 1 FROM ingestion_logs WHERE file_hash = ?", [file_hash]
    ).fetchone()

    if existing:
        print(f"Skipping '{file_name}' — already ingested (hash: {file_hash[:12]}...).")
        con.close()
        return

    # 2. Extract Layout-Preserved Markdown
    print("Parsing PDF to Markdown...")
    md_pages = pymupdf4llm.to_markdown(PDF_PATH, page_chunks=True)

    # 3. Recursive Chunking (with guaranteed unique page & chunk IDs)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n## ", "\n### ", "\n| ", "\n\n", "\n", " "]
    )

    chunks, metadatas, ids = [], [], []
    for page_num, page_doc in enumerate(md_pages, start=1):
        page_splits = text_splitter.split_text(page_doc["text"])
        for idx, split in enumerate(page_splits):
            if split.strip():
                chunk_id = f"{file_hash[:8]}_p{page_num}_c{idx}"
                chunks.append(split)
                metadatas.append({"source": file_name, "page": page_num})
                ids.append(chunk_id)

    # 4. Generate Embeddings & Upsert to ChromaDB
    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_or_create_collection(
        name="irctc_policy",
        metadata={"hnsw:space": "cosine"}
    )

    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch_texts = chunks[i:i + batch_size]
        batch_embs = get_embeddings(batch_texts)
        collection.upsert(
            ids=ids[i:i + batch_size],
            documents=batch_texts,
            embeddings=batch_embs,
            metadatas=metadatas[i:i + batch_size]
        )

    # 5. Record Successful Run in DuckDB
    con.execute(
        "INSERT INTO ingestion_logs VALUES (?, ?, ?, ?)",
        [file_name, file_hash, len(chunks), datetime.now()]
    )
    con.close()
    print(f"Done! Stored {len(chunks)} chunks in ChromaDB and logged metadata in DuckDB.")

if __name__ == "__main__":
    run_ingestion()