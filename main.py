"""FastAPI backend server for the RAG Support Agent.

Provides async REST endpoints for streaming/non-streaming queries, background batch 
ingestion, custom ticket creation, and system latency profiling.
"""

import os, time, uuid, logging, pathlib, json, asyncio
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

import psutil
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Request, Depends
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

# ── Local imports ───────────────────────────────────────────────────
from ingest import (
    ingest_directory, ingest_file, get_embedder, get_chroma, get_splitter,
    TICKETS_DIR, SUPPORTED, CHROMA_DIR, COLLECTION,
)
from agent import (
    ChatSession, run_agent_query, get_index, get_llm,
    build_agent, EMBED_MODEL,
)

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR   = pathlib.Path(__file__).parent
LOG_DIR    = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

API_KEY = os.environ.get("RAG_API_KEY", "").strip()  # empty = auth disabled

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "server.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("server")

# ── Background task state ───────────────────────────────────────────
_ingest_jobs: dict[str, dict] = {}


# ── Auth dependency ─────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verify_api_key(api_key: Optional[str] = Depends(api_key_header)):
    if not API_KEY:
        return  # auth disabled
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ── Lifespan: warm up models on startup ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Warming up embedding model and vector index...")
    t0 = time.time()
    try:
        get_index()  # loads embedder + chroma + index
        log.info(f"Warmup complete in {time.time()-t0:.1f}s")
        
        # Auto-ingest if empty
        _, collection = get_chroma()
        if collection.count() == 0:
            log.info("Vector database is empty. Auto-ingesting tickets from TICKETS_DIR...")
            ingest_directory(TICKETS_DIR)
            from agent import refresh_index
            refresh_index()
            log.info("Auto-ingestion and index refresh complete.")
    except Exception as e:
        log.warning(f"Warmup/Auto-ingest skipped ({e})", exc_info=True)
    yield
    log.info("Shutting down")


# ── App ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Support Agent API",
    description="Agentic RAG pipeline for customer support ticket analytics",
    version="0.4.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Latency profiling middleware ────────────────────────────────────
@app.middleware("http")
async def profile_latency(request: Request, call_next):
    t0 = time.time()
    proc = psutil.Process()
    mem_before = proc.memory_info().rss / (1024 * 1024)

    response = await call_next(request)

    elapsed = time.time() - t0
    mem_after = proc.memory_info().rss / (1024 * 1024)
    response.headers["X-Latency-Ms"] = str(round(elapsed * 1000))
    response.headers["X-Memory-Delta-MB"] = str(round(mem_after - mem_before, 1))

    log.info(
        f"{request.method} {request.url.path} | "
        f"{response.status_code} | {elapsed*1000:.0f}ms | "
        f"mem_delta={mem_after - mem_before:.1f}MB"
    )
    return response


# ── Request / Response models ───────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural language query", min_length=1)
    session_id: Optional[str] = Field(None, description="Chat session ID for multi-turn context")
    top_k: int = Field(8, ge=1, le=50, description="Number of chunks to retrieve")

class QueryResponse(BaseModel):
    session_id: Optional[str]
    turn: int
    query: str
    response: str
    latency_s: float
    mem_delta_mb: float

class IngestResponse(BaseModel):
    job_id: str
    status: str
    message: str

class IngestStatusResponse(BaseModel):
    job_id: str
    status: str
    result: Optional[dict] = None

class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    memory_mb: float
    cpu_percent: float
    collection_count: int
    active_sessions: int
    timestamp: str

class StatsResponse(BaseModel):
    collection_count: int
    memory_mb: float
    tickets_dir_files: int
    active_sessions: int
    pending_ingestions: int

class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    collection_count: int
    latency_s: float

class CustomTicketRequest(BaseModel):
    customer_name: str
    customer_email: str
    customer_age: int
    customer_gender: str
    product_purchased: str
    ticket_type: str
    ticket_subject: str
    ticket_description: str
    ticket_status: str = "Open"
    resolution: str = ""
    ticket_priority: str = "Low"
    ticket_channel: str = "Chat"
    first_response_time: str = ""
    time_to_resolution: str = ""
    customer_satisfaction_rating: str = ""


# ── Startup timestamp ──────────────────────────────────────────────
_start_time = time.time()


# ── Background ingestion worker ────────────────────────────────────
def _run_ingestion(job_id: str, directory: str):
    """Background task: ingest all files in directory."""
    _ingest_jobs[job_id]["status"] = "running"
    t0 = time.time()
    try:
        result = ingest_directory(pathlib.Path(directory))
        result["latency_s"] = round(time.time() - t0, 2)
        _ingest_jobs[job_id]["status"] = "completed"
        _ingest_jobs[job_id]["result"] = result
        log.info(f"Ingestion job {job_id} completed: {result}")
    except Exception as e:
        _ingest_jobs[job_id]["status"] = "failed"
        _ingest_jobs[job_id]["result"] = {"error": str(e)}
        log.error(f"Ingestion job {job_id} failed: {e}", exc_info=True)


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def read_root():
    """Serve the chat frontend UI."""
    ui_path = BASE_DIR / "index.html"
    if ui_path.exists():
        return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Chat UI file not found</h1>")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Liveness probe with system metrics."""
    proc = psutil.Process()
    _, collection = get_chroma()
    return HealthResponse(
        status="ok",
        uptime_s=round(time.time() - _start_time, 1),
        memory_mb=round(proc.memory_info().rss / (1024 * 1024), 1),
        cpu_percent=proc.cpu_percent(interval=0.1),
        collection_count=collection.count(),
        active_sessions=len(ChatSession.list_sessions()),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/stats", response_model=StatsResponse, tags=["System"])
async def stats():
    """Corpus and server statistics."""
    _, collection = get_chroma()
    proc = psutil.Process()
    return StatsResponse(
        collection_count=collection.count(),
        memory_mb=round(proc.memory_info().rss / (1024 * 1024), 1),
        tickets_dir_files=len([f for f in TICKETS_DIR.iterdir() if f.is_file()]),
        active_sessions=len(ChatSession.list_sessions()),
        pending_ingestions=sum(1 for j in _ingest_jobs.values() if j["status"] == "running"),
    )


# ── Ingestion ───────────────────────────────────────────────────────

@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"],
          dependencies=[Depends(verify_api_key)])
async def ingest(background_tasks: BackgroundTasks):
    """Trigger async batch ingestion of all files in the tickets directory."""
    # Prevent concurrent ingestions
    running = [j for j in _ingest_jobs.values() if j["status"] == "running"]
    if running:
        raise HTTPException(409, "An ingestion job is already running")

    job_id = str(uuid.uuid4())[:8]
    _ingest_jobs[job_id] = {"status": "queued", "result": None, "created": datetime.now(timezone.utc).isoformat()}
    background_tasks.add_task(_run_ingestion, job_id, str(TICKETS_DIR))
    log.info(f"Ingestion job {job_id} queued")

    return IngestResponse(job_id=job_id, status="queued", message="Ingestion started in background")


@app.get("/ingest/{job_id}", response_model=IngestStatusResponse, tags=["Ingestion"])
async def ingest_status(job_id: str):
    """Check the status of an ingestion job."""
    if job_id not in _ingest_jobs:
        raise HTTPException(404, f"Job {job_id} not found")
    job = _ingest_jobs[job_id]
    return IngestStatusResponse(job_id=job_id, status=job["status"], result=job["result"])


@app.post("/upload", response_model=UploadResponse, tags=["Ingestion"],
          dependencies=[Depends(verify_api_key)])
async def upload_ticket(file: UploadFile = File(...)):
    """Upload and immediately ingest a single ticket file (.txt or .pdf)."""
    if not any(file.filename.endswith(ext) for ext in SUPPORTED):
        raise HTTPException(400, f"Unsupported file type. Allowed: {SUPPORTED}")

    t0 = time.time()
    dest = TICKETS_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)
    log.info(f"Uploaded: {file.filename} ({len(content)} bytes)")

    embedder = get_embedder()
    _, collection = get_chroma()
    splitter = get_splitter()
    chunks = ingest_file(dest, embedder, collection, splitter)

    return UploadResponse(
        filename=file.filename,
        chunks_created=chunks,
        collection_count=collection.count(),
        latency_s=round(time.time() - t0, 2),
    )


# ── Query ───────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, tags=["Query"],
          dependencies=[Depends(verify_api_key)])
async def query(req: QueryRequest):
    """Run an agent RAG query. Creates/reuses a chat session for multi-turn context."""
    session = ChatSession.get_or_create(req.session_id)
    try:
        result = await run_agent_query(req.query, session)
    except Exception as e:
        log.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(500, f"Agent error: {e}")

    return QueryResponse(
        session_id=result["session_id"],
        turn=result["turn"],
        query=result["query"],
        response=result["response"],
        latency_s=result["latency_s"],
        mem_delta_mb=result["mem_delta_mb"],
    )


@app.post("/query/stream", tags=["Query"], dependencies=[Depends(verify_api_key)])
async def query_stream(req: QueryRequest):
    """Run an agent RAG query with Server-Sent Events streaming.

    Each SSE event is a JSON object with a 'type' field:
      - type=token: partial response text
      - type=source: source node metadata
      - type=done: final response with latency stats
      - type=error: error message
    """
    session = ChatSession.get_or_create(req.session_id)

    async def event_generator():
        proc = psutil.Process()
        mem_before = proc.memory_info().rss / (1024 * 1024)
        t0 = time.time()

        try:
            agent, memory = build_agent(session)
            handler = agent.run(req.query, memory=memory)

            # Stream intermediate events
            async for event in handler.stream_events():
                event_type = type(event).__name__
                if hasattr(event, 'delta') and event.delta:
                    yield f"data: {json.dumps({'type': 'token', 'content': event.delta})}\n\n"
                elif hasattr(event, 'tool_name'):
                    yield f"data: {json.dumps({'type': 'tool_call', 'tool': event.tool_name, 'kwargs': str(getattr(event, 'tool_kwargs', {}))})}\n\n"

            # Get final result
            response = await handler
            elapsed = time.time() - t0
            mem_after = proc.memory_info().rss / (1024 * 1024)

            if session:
                session.turn_count += 1

            final = {
                "type": "done",
                "session_id": session.session_id,
                "turn": session.turn_count,
                "response": str(response),
                "latency_s": round(elapsed, 2),
                "mem_delta_mb": round(mem_after - mem_before, 1),
            }
            yield f"data: {json.dumps(final)}\n\n"

        except Exception as e:
            log.error(f"Stream query failed: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Sessions ────────────────────────────────────────────────────────

@app.get("/sessions", tags=["Sessions"])
async def list_sessions():
    """List all active chat sessions."""
    return ChatSession.list_sessions()


@app.delete("/sessions/{session_id}", tags=["Sessions"])
async def clear_session(session_id: str):
    """Clear a chat session's memory."""
    if session_id not in ChatSession._sessions:
        raise HTTPException(404, f"Session {session_id} not found")
    del ChatSession._sessions[session_id]
    return {"status": "deleted", "session_id": session_id}


def get_next_ticket_id() -> int:
    import csv
    csv_path = TICKETS_DIR / "customer_support_tickets.csv"
    if not csv_path.exists():
        return 1
    max_id = 0
    try:
        with open(csv_path, mode="r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                val = row.get("Ticket ID", "").strip()
                if val.isdigit():
                    max_id = max(max_id, int(val))
    except Exception:
        pass
    return max_id + 1

def append_ticket_to_csv(ticket_data: dict) -> str:
    import csv
    csv_path = TICKETS_DIR / "customer_support_tickets.csv"
    headers = [
        "Ticket ID", "Customer Name", "Customer Email", "Customer Age", "Customer Gender",
        "Product Purchased", "Date of Purchase", "Ticket Type", "Ticket Subject",
        "Ticket Description", "Ticket Status", "Resolution", "Ticket Priority",
        "Ticket Channel", "First Response Time", "Time to Resolution",
        "Customer Satisfaction Rating"
    ]
    
    file_exists = csv_path.exists()
    
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(ticket_data)
        
    return str(ticket_data["Ticket ID"])

@app.post("/tickets", tags=["Ingestion"])
async def create_custom_ticket(req: CustomTicketRequest):
    """Create a new custom ticket, append it to the CSV database, and ingest it."""
    try:
        next_id = get_next_ticket_id()
        date_of_purchase = datetime.now().strftime("%Y-%m-%d")
        
        ticket_row = {
            "Ticket ID": next_id,
            "Customer Name": req.customer_name,
            "Customer Email": req.customer_email,
            "Customer Age": req.customer_age,
            "Customer Gender": req.customer_gender,
            "Product Purchased": req.product_purchased,
            "Date of Purchase": date_of_purchase,
            "Ticket Type": req.ticket_type,
            "Ticket Subject": req.ticket_subject,
            "Ticket Description": req.ticket_description,
            "Ticket Status": req.ticket_status,
            "Resolution": req.resolution,
            "Ticket Priority": req.ticket_priority,
            "Ticket Channel": req.ticket_channel,
            "First Response Time": req.first_response_time,
            "Time to Resolution": req.time_to_resolution,
            "Customer Satisfaction Rating": req.customer_satisfaction_rating
        }
        
        append_ticket_to_csv(ticket_row)
        
        # Trigger immediate ingestion for this CSV file
        csv_path = TICKETS_DIR / "customer_support_tickets.csv"
        embedder = get_embedder()
        _, collection = get_chroma()
        splitter = get_splitter()
        
        new_chunks = ingest_file(csv_path, embedder, collection, splitter)
        
        # Refresh the llama-index cached index to include the new ticket
        from agent import refresh_index
        refresh_index()
        
        return {
            "status": "success",
            "ticket_id": f"TKT-{next_id}",
            "chunks_created": new_chunks,
            "message": f"Ticket TKT-{next_id} successfully created and indexed."
        }
    except Exception as e:
        log.error(f"Failed to create custom ticket: {e}", exc_info=True)
        raise HTTPException(500, f"Failed to create ticket: {e}")


# ── Profiling endpoint ─────────────────────────────────────────────

@app.post("/profile/ingest", tags=["Profiling"], dependencies=[Depends(verify_api_key)])
async def profile_ingestion(batch_sizes: list[int] = [8, 16, 32, 64]):
    """Profile ingestion latency across different embedding batch sizes.
    Returns timing for each batch size without persisting to ChromaDB.
    """
    from sentence_transformers import SentenceTransformer
    import timeit

    embedder = SentenceTransformer(EMBED_MODEL)
    # Collect sample texts from existing tickets
    sample_texts = []
    for f in sorted(TICKETS_DIR.iterdir()):
        if f.suffix == ".txt":
            sample_texts.append(f.read_text(encoding="utf-8", errors="replace")[:500])
        if len(sample_texts) >= 20:
            break

    if not sample_texts:
        raise HTTPException(400, "No ticket files found for profiling")

    results = {}
    for bs in batch_sizes:
        def encode_batch():
            embedder.encode(sample_texts, batch_size=bs, show_progress_bar=False)

        elapsed = timeit.timeit(encode_batch, number=3) / 3
        results[f"batch_{bs}"] = {
            "batch_size": bs,
            "num_texts": len(sample_texts),
            "avg_latency_s": round(elapsed, 3),
            "texts_per_sec": round(len(sample_texts) / elapsed, 1),
        }
        log.info(f"Profile | batch_size={bs} | avg={elapsed:.3f}s | throughput={len(sample_texts)/elapsed:.1f} texts/s")

    return {"profiling_results": results, "sample_count": len(sample_texts)}


# ── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
