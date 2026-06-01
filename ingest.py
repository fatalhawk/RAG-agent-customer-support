"""
RAG Ingestion Pipeline
- Watches ./tickets directory for new .txt/.pdf files
- Chunks documents with SentenceSplitter (512-1024 tokens, 200 overlap)
- Embeds with all-MiniLM-L6-v2
- Stores in persistent ChromaDB
- Exposes FastAPI upload endpoint
- Background RQ worker for batch ingestion
"""

import os, time, logging, pathlib, hashlib, json
from contextlib import asynccontextmanager
from typing import Optional

import psutil
import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from sentence_transformers import SentenceTransformer
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# ── Config ──────────────────────────────────────────────────────────
TICKETS_DIR = pathlib.Path("/tmp/tickets") if pathlib.Path("/tmp").exists() else pathlib.Path(__file__).parent / "tickets"
CHROMA_DIR  = pathlib.Path("/tmp/chroma_db") if pathlib.Path("/tmp").exists() else pathlib.Path(__file__).parent / "chroma_db"
LOG_DIR     = pathlib.Path(__file__).parent / "logs"
SUPPORTED   = {".txt", ".pdf", ".csv"}
CHUNK_SIZE  = 768          # tokens (mid-range of 512-1024)
CHUNK_OVERLAP = 200
EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION  = "support_tickets"

TICKETS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

local_tickets = pathlib.Path(__file__).parent / "tickets"
if TICKETS_DIR != local_tickets and local_tickets.exists():
    import shutil
    for f in local_tickets.iterdir():
        if f.is_file() and not (TICKETS_DIR / f.name).exists():
            try:
                shutil.copy(f, TICKETS_DIR / f.name)
            except Exception:
                pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "ingest.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("ingest")


# ── Core components ─────────────────────────────────────────────────
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)

def get_chroma():
    local_dir = pathlib.Path(__file__).parent / "chroma_db"
    if CHROMA_DIR != local_dir and not CHROMA_DIR.exists() and local_dir.exists():
        import shutil
        try:
            shutil.copytree(local_dir, CHROMA_DIR)
            log.info(f"Initialized {CHROMA_DIR} from {local_dir}")
        except Exception as e:
            log.error(f"Failed to copy chroma_db to tmp: {e}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection

def get_splitter():
    return SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def load_file(path: pathlib.Path) -> Optional[str]:
    """Load text from .txt or .pdf files."""
    if path.suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    elif path.suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return None


import re

def extract_ticket_metadata(text: str) -> dict:
    """Parse structured header fields from a ticket's raw text."""
    meta = {}
    patterns = {
        "ticket_id":      r"Ticket ID:\s*(.+)",
        "date_str":       r"Date:\s*(\d{4}-\d{2}-\d{2})",
        "client":         r"Client:\s*([^(]+)",
        "client_type":    r"Client:\s*[^(]+\(([^)]+)\)",
        "category":       r"Category:\s*(.+)",
        "severity":       r"Severity:\s*(.+)",
        "title":          r"Title:\s*(.+)",
        "affected_users": r"Affected Users:\s*(\d+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            val = m.group(1).strip()
            meta[key] = int(val) if key == "affected_users" else val
    # Store date as epoch int for ChromaDB range queries
    if "date_str" in meta:
        from datetime import datetime
        meta["date_epoch"] = int(datetime.strptime(meta["date_str"], "%Y-%m-%d").timestamp())
    return meta


def file_hash(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def ingest_file(path: pathlib.Path, embedder, collection, splitter) -> int:
    """Ingest a single file: load → chunk → embed → store. Returns chunk count."""
    if path.suffix == ".csv":
        import csv
        from datetime import datetime
        
        # Read all rows from the CSV
        rows = []
        try:
            with open(path, mode="r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(row)
        except Exception as e:
            log.error(f"Failed to read CSV {path.name}: {e}")
            return 0

        documents = []
        ids = []
        metadatas = []
        
        cat_map = {
            "technical issue": "bug",
            "billing inquiry": "billing",
            "cancellation request": "billing",
            "refund request": "billing",
            "product inquiry": "feature_request"
        }
        
        for row in rows:
            def safe_get(key: str) -> str:
                val = row.get(key)
                return str(val).strip() if val is not None else ""

            tid_raw = safe_get("Ticket ID")
            if not tid_raw:
                continue
            
            ticket_id = f"TKT-{tid_raw}"
            
            # Check if already ingested
            existing = collection.get(where={"ticket_id": ticket_id})
            if existing and existing["ids"]:
                continue
            
            cust_name = safe_get("Customer Name")
            cust_email = safe_get("Customer Email")
            cust_age = safe_get("Customer Age")
            cust_gender = safe_get("Customer Gender")
            prod_purchased = safe_get("Product Purchased")
            date_purchase = safe_get("Date of Purchase")
            ticket_type = safe_get("Ticket Type")
            ticket_subject = safe_get("Ticket Subject")
            ticket_desc = safe_get("Ticket Description")
            ticket_status = safe_get("Ticket Status")
            resolution = safe_get("Resolution")
            priority = safe_get("Ticket Priority")
            channel = safe_get("Ticket Channel")
            first_resp = safe_get("First Response Time")
            time_res = safe_get("Time to Resolution")
            satisfaction = safe_get("Customer Satisfaction Rating")
            
            category = cat_map.get(ticket_type.lower(), "bug")
            severity = priority.lower() if priority.lower() in ["critical", "high", "medium", "low"] else "low"
            client_type = "startup"
            
            text_repr = f"""Ticket ID: {ticket_id}
Date: {date_purchase}
Client: {cust_name} ({client_type})
Category: {category}
Severity: {severity}
Title: {ticket_subject}
============================================================

Description:
{ticket_desc}

Resolution Status: {ticket_status}
Resolution: {resolution}

---
Submitted by: {cust_email}
Customer Age: {cust_age}
Customer Gender: {cust_gender}
Product Purchased: {prod_purchased}
Ticket Channel: {channel}
First Response Time: {first_resp}
Time to Resolution: {time_res}
Customer Satisfaction Rating: {satisfaction}
Affected Users: 1
"""
            ticket_meta = {
                "ticket_id": ticket_id,
                "date_str": date_purchase if date_purchase else datetime.now().strftime("%Y-%m-%d"),
                "client": cust_name,
                "client_type": client_type,
                "category": category,
                "severity": severity,
                "title": ticket_subject,
                "affected_users": 1,
            }
            if date_purchase:
                try:
                    ticket_meta["date_epoch"] = int(datetime.strptime(date_purchase, "%Y-%m-%d").timestamp())
                except Exception:
                    ticket_meta["date_epoch"] = int(time.time())
            else:
                ticket_meta["date_epoch"] = int(time.time())
                
            fhash = hashlib.sha256(text_repr.encode('utf-8')).hexdigest()[:16]
            chunk_id = f"{fhash}_0"
            
            chunk_meta = {
                "source": path.name,
                "source_hash": fhash,
                "chunk_index": 0,
                "total_chunks": 1,
            }
            chunk_meta.update(ticket_meta)
            
            documents.append(text_repr)
            ids.append(chunk_id)
            metadatas.append(chunk_meta)
            
        if not ids:
            return 0
            
        batch_size = 50
        total_inserted = 0
        for i in range(0, len(ids), batch_size):
            b_ids = ids[i:i+batch_size]
            b_docs = documents[i:i+batch_size]
            b_meta = metadatas[i:i+batch_size]
            
            embeddings = embedder.encode(b_docs, show_progress_bar=False, batch_size=32).tolist()
            collection.add(ids=b_ids, embeddings=embeddings, documents=b_docs, metadatas=b_meta)
            total_inserted += len(b_ids)
            
        log.info(f"Ingested {total_inserted} new rows from {path.name}")
        return total_inserted

    text = load_file(path)
    if not text or not text.strip():
        log.warning(f"Skipping empty/unreadable: {path.name}")
        return 0

    fhash = file_hash(path)
    existing = collection.get(where={"source_hash": fhash})
    if existing and existing["ids"]:
        log.info(f"Already ingested (hash={fhash}): {path.name}")
        return 0

    # Extract structured metadata from ticket headers
    ticket_meta = extract_ticket_metadata(text)

    doc = Document(text=text, metadata={"source": path.name, "source_hash": fhash, **ticket_meta})
    nodes = splitter.get_nodes_from_documents([doc])

    ids, embeddings, documents, metadatas = [], [], [], []
    for i, node in enumerate(nodes):
        chunk_id = f"{fhash}_{i}"
        ids.append(chunk_id)
        documents.append(node.text)
        # Build per-chunk metadata with all ticket fields for filtering
        chunk_meta = {
            "source": path.name,
            "source_hash": fhash,
            "chunk_index": i,
            "total_chunks": len(nodes),
        }
        chunk_meta.update(ticket_meta)
        metadatas.append(chunk_meta)

    if not ids:
        return 0

    embeddings = embedder.encode(documents, show_progress_bar=False, batch_size=32).tolist()
    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    log.info(f"Ingested {len(ids)} chunks from {path.name} | meta={ticket_meta}")
    return len(ids)


def ingest_directory(directory: pathlib.Path = TICKETS_DIR) -> dict:
    """Batch-ingest all supported files in a directory."""
    embedder = get_embedder()
    _, collection = get_chroma()
    splitter = get_splitter()

    proc = psutil.Process()
    mem_before = proc.memory_info().rss / (1024 * 1024)
    t0 = time.time()

    total_chunks = 0
    files_processed = 0
    for f in sorted(directory.iterdir()):
        if f.suffix in SUPPORTED and f.is_file():
            chunks = ingest_file(f, embedder, collection, splitter)
            total_chunks += chunks
            if chunks > 0:
                files_processed += 1

    elapsed = time.time() - t0
    mem_after = proc.memory_info().rss / (1024 * 1024)

    stats = {
        "files_processed": files_processed,
        "total_chunks": total_chunks,
        "elapsed_seconds": round(elapsed, 2),
        "mem_before_mb": round(mem_before, 1),
        "mem_after_mb": round(mem_after, 1),
        "mem_delta_mb": round(mem_after - mem_before, 1),
        "collection_count": collection.count(),
    }
    log.info(f"Batch ingestion complete: {json.dumps(stats, indent=2)}")
    return stats


def query_similar(query: str, top_k: int = 5) -> list[dict]:
    """Query ChromaDB for similar chunks."""
    embedder = get_embedder()
    _, collection = get_chroma()
    qvec = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=qvec, n_results=top_k)

    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "id": results["ids"][0][i],
            "score": round(1 - results["distances"][0][i], 4),  # cosine similarity
            "text": results["documents"][0][i][:300] + "...",
            "metadata": results["metadatas"][0][i],
        })
    return hits


# ── Watchdog handler ────────────────────────────────────────────────
class TicketHandler(FileSystemEventHandler):
    def __init__(self):
        self.embedder = get_embedder()
        _, self.collection = get_chroma()
        self.splitter = get_splitter()

    def on_created(self, event):
        if event.is_directory:
            return
        path = pathlib.Path(event.src_path)
        if path.suffix in SUPPORTED:
            log.info(f"New file detected: {path.name}")
            time.sleep(0.5)  # wait for write completion
            ingest_file(path, self.embedder, self.collection, self.splitter)


def start_watcher():
    handler = TicketHandler()
    observer = Observer()
    observer.schedule(handler, str(TICKETS_DIR), recursive=False)
    observer.start()
    log.info(f"Watching {TICKETS_DIR} for new tickets...")
    return observer


# ── FastAPI ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(application):
    observer = start_watcher()
    yield
    observer.stop()
    observer.join()

app = FastAPI(title="RAG Ingestion API", version="0.1.0", lifespan=lifespan)

@app.post("/upload")
async def upload_ticket(file: UploadFile = File(...)):
    if not any(file.filename.endswith(ext) for ext in SUPPORTED):
        raise HTTPException(400, f"Unsupported file type. Allowed: {SUPPORTED}")

    dest = TICKETS_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)
    log.info(f"Uploaded: {file.filename} ({len(content)} bytes)")

    embedder = get_embedder()
    _, collection = get_chroma()
    splitter = get_splitter()
    chunks = ingest_file(dest, embedder, collection, splitter)
    return {"filename": file.filename, "chunks_created": chunks, "collection_count": collection.count()}

@app.get("/query")
def search(q: str, top_k: int = 5):
    return query_similar(q, top_k)

@app.get("/stats")
def stats():
    _, collection = get_chroma()
    proc = psutil.Process()
    return {
        "collection_count": collection.count(),
        "memory_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "tickets_dir_files": len(list(TICKETS_DIR.iterdir())),
    }

@app.post("/ingest")
def trigger_ingest():
    return ingest_directory()


# ── CLI ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG Ingestion Pipeline")
    parser.add_argument("--ingest", action="store_true", help="Batch ingest tickets directory")
    parser.add_argument("--query", type=str, help="Run a similarity query")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI server with watchdog")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results for query")
    args = parser.parse_args()

    if args.ingest:
        stats = ingest_directory()
        print(json.dumps(stats, indent=2))
    elif args.query:
        hits = query_similar(args.query, args.top_k)
        for h in hits:
            print(f"\n[{h['score']:.4f}] {h['metadata']['source']}")
            print(f"  {h['text']}")
    elif args.serve:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        parser.print_help()
