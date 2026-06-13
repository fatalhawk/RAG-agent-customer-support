# customer-support-RAG-agent

An Agentic RAG (Retrieval-Augmented Generation) pipeline for customer support ticket analytics, built with FastAPI and LlamaIndex.

Live at - <https://huggingface.co/spaces/fatalhawk/Customer-Support-RAG-Agent>

## Features

- **FastAPI Backend**: Async endpoints with background batch ingestion, SSE streaming, API key authentication, and latency/memory profiling.
- **Agentic RAG**: Powered by a LlamaIndex `ReActAgent` that autonomously routes queries to specialized tools:
  - `vector_search`: Semantic similarity search over the ticket corpus.
  - `filtered_search`: Metadata-filtered retrieval by client type, severity, category, and date.
  - `ticket_lookup`: Exact ticket ID lookup.
  - `corpus_stats`: Aggregate statistics about the knowledge base.
- **Multi-turn Chat Memory**: Maintains context across sessions.
- **Background Ingestion**: Asynchronous batch ingestion of tickets (`.txt`, `.pdf`, `.docx`, `.csv`).
- **Vector Database**: Uses ChromaDB for persistent vector storage.
- **Embeddings**: HuggingFace `all-MiniLM-L6-v2` via `sentence-transformers`.
- **LLM Support**: Supports Groq (`llama-3.3-70b-versatile`) or Hugging Face Inference API.

## Requirements

Ensure you have Python installed, then install the dependencies:

```bash
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the root directory:

```env
# Choose one of the following for LLM inference:
GROQ_API_KEY=your_groq_key
# OR
HF_TOKEN=your_huggingface_token

# Optional: Set API key for FastAPI endpoints
RAG_API_KEY=your_secret_api_key
```

## Running the Application

### 1. Start the API Server

```bash
uvicorn main:app --reload --port 8000
```

- **Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Interactive UI**: [http://localhost:8000/](http://localhost:8000/)

### 2. CLI/REPL Mode

You can interact with the agent directly from the terminal without starting the server:

```bash
# Interactive REPL
python agent.py

# Single-shot query
python agent.py --query "How many critical priority tickets do we have?"
```

## Running with Docker

You can run the entire application stack (API server, background worker, and Redis) using Docker Compose.

1. Ensure your `.env` file contains the required API keys (e.g., `GROQ_API_KEY`).
2. Build and start the services:
   ```bash
   docker-compose up --build
   ```
3. Access the application:
   - FastAPI Server & Chat UI: [http://localhost:8000](http://localhost:8000)
   - API Documentation: [http://localhost:8000/docs](http://localhost:8000/docs)

The Docker Compose setup maps directories `./chroma_db` and `./tickets` to persist database state and ticket files.

## API Endpoints

- `GET /health` — Liveness probe and system stats
- `GET /stats` — Corpus and memory statistics
- `POST /ingest` — Trigger async batch ingestion of all files in the `tickets` directory
- `POST /upload` — Upload and ingest a single ticket file
- `POST /query` — Run an agent RAG query (full response)
- `POST /query/stream` — Run an agent RAG query with Server-Sent Events (SSE) streaming
- `POST /tickets` — Create, append to CSV, and ingest a custom ticket
- `GET /sessions` — List active chat sessions
- `DELETE /sessions/{id}` — Clear a chat session
