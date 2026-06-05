"""Support analytics ReActAgent using LlamaIndex.

Autonomously routes user queries to tools: vector search, metadata-filtered search,
ticket lookup, and aggregate corpus statistics.
"""

import os, sys, time, json, logging, pathlib, asyncio, uuid
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, Field

import chromadb
import psutil

from llama_index.core import VectorStoreIndex, Settings, StorageContext
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool, ToolMetadata
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    FilterOperator,
    FilterCondition,
)
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR    = pathlib.Path(__file__).parent
CHROMA_DIR  = pathlib.Path("/tmp/chroma_db") if pathlib.Path("/tmp").exists() else BASE_DIR / "chroma_db"
LOG_DIR     = BASE_DIR / "logs"
COLLECTION  = "support_tickets"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 8
SIM_CUTOFF  = 0.15

LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "agent.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("agent")


# ── Pydantic models for structured output ───────────────────────────

class TicketSummary(BaseModel):
    """Summary of a single support ticket."""
    ticket_id: str = Field(description="Ticket identifier")
    client: str = Field(description="Client name")
    client_type: str = Field(description="Client tier: enterprise, mid-market, or startup")
    category: str = Field(description="Issue category")
    severity: str = Field(description="Severity level")
    date: str = Field(description="Ticket date YYYY-MM-DD")
    title: str = Field(description="Short title of the issue")
    root_cause: str = Field(default="", description="Identified or suspected root cause")
    affected_users: int = Field(default=0, description="Number of affected users")

class AnalyticsSummary(BaseModel):
    """Structured analytics report over a set of tickets."""
    query: str = Field(description="The original analytics question")
    time_range: str = Field(default="", description="Date range covered")
    total_tickets: int = Field(description="Total tickets analyzed")
    by_severity: dict[str, int] = Field(default_factory=dict, description="Count per severity level")
    by_category: dict[str, int] = Field(default_factory=dict, description="Count per category")
    by_client_type: dict[str, int] = Field(default_factory=dict, description="Count per client tier")
    key_findings: list[str] = Field(default_factory=list, description="Top-level findings")
    tickets: list[TicketSummary] = Field(default_factory=list, description="Individual ticket summaries")

class ChatSession:
    """In-memory chat session with optional Redis persistence."""

    _sessions: dict[str, "ChatSession"] = {}

    def __init__(self, session_id: str, token_limit: int = 3000):
        self.session_id = session_id
        self.token_limit = token_limit
        self.memory = ChatMemoryBuffer(token_limit=token_limit)
        self.created_at = datetime.now().isoformat()
        self.turn_count = 0

    @classmethod
    def get_or_create(cls, session_id: Optional[str] = None, token_limit: int = 3000) -> "ChatSession":
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]
        if session_id not in cls._sessions:
            cls._sessions[session_id] = cls(session_id, token_limit)
            log.info(f"New session: {session_id}")
        return cls._sessions[session_id]

    @classmethod
    def list_sessions(cls) -> list[dict]:
        return [
            {"session_id": s.session_id, "turns": s.turn_count, "created": s.created_at}
            for s in cls._sessions.values()
        ]


# ── Shared infra ────────────────────────────────────────────────────

_index_cache: Optional[VectorStoreIndex] = None
_llm_cache = None

def get_llm():
    global _llm_cache
    if _llm_cache is not None:
        return _llm_cache
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")).strip()

    if groq_key:
        _llm_cache = Groq(model="llama-3.3-70b-versatile", api_key=groq_key)
        log.info("Groq LLM initialized: llama-3.3-70b-versatile")
    elif hf_token:
        from llama_index.llms.openai_like import OpenAILike
        _llm_cache = OpenAILike(
            model="meta-llama/Llama-3.3-70B-Instruct",
            api_base="https://api-inference.huggingface.co/v1/",
            api_key=hf_token,
            is_chat_model=True,
            timeout=60.0
        )
        log.info("Hugging Face Inference API LLM initialized: meta-llama/Llama-3.3-70B-Instruct")
    else:
        raise RuntimeError("Neither GROQ_API_KEY nor HF_TOKEN is set in the environment.")
    return _llm_cache


def get_index() -> VectorStoreIndex:
    global _index_cache
    if _index_cache is not None:
        return _index_cache

    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    Settings.embed_model = embed_model
    Settings.llm = get_llm()

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    chroma_collection = chroma_client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"},
    )
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    _index_cache = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
    )
    log.info(f"Index loaded — {chroma_collection.count()} vectors")
    return _index_cache


def refresh_index():
    global _index_cache
    _index_cache = None
    return get_index()



# ── Tool functions ──────────────────────────────────────────────────

def vector_search(query: str = "", top_k: int = 5, **kwargs) -> str:
    """Search the support ticket knowledge base using semantic similarity.
    Use this for general questions about tickets, bugs, issues, etc.
    Args:
        query: Natural language search query about support tickets.
        top_k: Number of results to return (default 5).
    Returns: Relevant ticket excerpts with metadata.
    """
    if not query and 'input' in kwargs:
        query = kwargs['input']
    if not query:
        query = "support tickets"
    t0 = time.time()
    index = get_index()
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)

    results = []
    for n in nodes:
        meta = n.metadata
        results.append(
            f"[Score: {n.score:.3f}] {meta.get('ticket_id','')} | "
            f"{meta.get('client','')} ({meta.get('client_type','')}) | "
            f"{meta.get('category','')}/{meta.get('severity','')} | {meta.get('date_str','')}\n"
            f"Title: {meta.get('title','')}\n"
            f"{n.text[:400]}"
        )
    elapsed = time.time() - t0
    log.info(f"vector_search | q='{query[:50]}' | top_k={top_k} | hits={len(results)} | {elapsed:.2f}s")
    return "\n\n---\n\n".join(results) if results else "No relevant tickets found."


def filtered_search(
    query: str = "",
    client_type: str = "",
    severity: str = "",
    category: str = "",
    date_from: str = "",
    date_to: str = "",
    top_k: int = 8,
    **kwargs,
) -> str:
    """Search tickets with metadata filters. You MUST pass the filter parameters explicitly.
    Example: filtered_search(query="bugs", client_type="enterprise", severity="critical")
    Args:
        query: Natural language search query describing what to find.
        client_type: Filter by client tier. Must be one of: 'enterprise', 'mid-market', 'startup'. Leave empty for all.
        severity: Filter by severity. Must be one of: 'critical', 'high', 'medium', 'low'. Leave empty for all.
        category: Filter by category. Must be one of: 'bug', 'performance', 'security', 'billing', 'feature_request'. Leave empty for all.
        date_from: Filter tickets on or after this date (YYYY-MM-DD). Leave empty for no lower bound.
        date_to: Filter tickets on or before this date (YYYY-MM-DD). Leave empty for no upper bound.
        top_k: Number of results to return (default 8).
    Returns: Filtered ticket excerpts with metadata.
    """
    # Handle LLM passing 'input' instead of 'query'
    if not query and 'input' in kwargs:
        query = kwargs.pop('input')
    if not query:
        query = "support tickets"
    t0 = time.time()
    filters = []

    if client_type:
        filters.append(MetadataFilter(key="client_type", value=client_type.strip().lower(), operator=FilterOperator.EQ))
    if severity:
        filters.append(MetadataFilter(key="severity", value=severity.strip().lower(), operator=FilterOperator.EQ))
    if category:
        filters.append(MetadataFilter(key="category", value=category.strip().lower(), operator=FilterOperator.EQ))
    if date_from:
        epoch = int(datetime.strptime(date_from.strip(), "%Y-%m-%d").timestamp())
        filters.append(MetadataFilter(key="date_epoch", value=epoch, operator=FilterOperator.GTE))
    if date_to:
        epoch = int(datetime.strptime(date_to.strip(), "%Y-%m-%d").timestamp())
        filters.append(MetadataFilter(key="date_epoch", value=epoch, operator=FilterOperator.LTE))

    index = get_index()
    retriever_kwargs = {"similarity_top_k": top_k}
    if filters:
        retriever_kwargs["filters"] = MetadataFilters(filters=filters, condition=FilterCondition.AND)

    retriever = index.as_retriever(**retriever_kwargs)
    nodes = retriever.retrieve(query)

    applied = []
    if client_type: applied.append(f"client_type={client_type}")
    if severity: applied.append(f"severity={severity}")
    if category: applied.append(f"category={category}")
    if date_from: applied.append(f"date_from={date_from}")
    if date_to: applied.append(f"date_to={date_to}")

    results = []
    for n in nodes:
        meta = n.metadata
        results.append(
            f"[Score: {n.score:.3f}] {meta.get('ticket_id','')} | "
            f"{meta.get('client','')} ({meta.get('client_type','')}) | "
            f"{meta.get('category','')}/{meta.get('severity','')} | {meta.get('date_str','')}\n"
            f"Title: {meta.get('title','')}\n"
            f"{n.text[:400]}"
        )
    elapsed = time.time() - t0
    filter_str = ", ".join(applied) if applied else "none"
    log.info(f"filtered_search | filters=[{filter_str}] | hits={len(results)} | {elapsed:.2f}s")

    header = f"Filters applied: {filter_str}\nResults: {len(results)}\n"
    return header + "\n\n---\n\n".join(results) if results else f"No tickets found matching filters: {filter_str}"


def ticket_lookup(ticket_id: str = "", **kwargs) -> str:
    """Look up a specific ticket by its exact ID (e.g., TKT-10001).
    Use this when the user asks about a specific ticket number.
    Args:
        ticket_id: Exact ticket ID string like 'TKT-10001'.
    Returns: Full ticket content and metadata.
    """
    if not ticket_id and 'input' in kwargs:
        ticket_id = kwargs['input']
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_or_create_collection(name=COLLECTION)
    results = collection.get(where={"ticket_id": ticket_id.strip().upper()}, include=["documents", "metadatas"])

    if not results["ids"]:
        return f"Ticket {ticket_id} not found in the knowledge base."

    parts = []
    for i, doc in enumerate(results["documents"]):
        meta = results["metadatas"][i]
        parts.append(
            f"Ticket: {meta.get('ticket_id','')}\n"
            f"Client: {meta.get('client','')} ({meta.get('client_type','')})\n"
            f"Category: {meta.get('category','')} | Severity: {meta.get('severity','')}\n"
            f"Date: {meta.get('date_str','')}\n"
            f"Title: {meta.get('title','')}\n"
            f"Affected Users: {meta.get('affected_users','')}\n\n"
            f"{doc}"
        )
    log.info(f"ticket_lookup | id={ticket_id} | chunks={len(parts)}")
    return "\n\n".join(parts)


def corpus_stats(**kwargs) -> str:
    """Get aggregate statistics about the support ticket knowledge base.
    Use this when the user asks about total counts, breakdowns, or overview
    of what's in the system. Takes no required arguments.
    Returns: JSON summary of corpus statistics.
    """
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_or_create_collection(name=COLLECTION)
    all_data = collection.get(include=["metadatas"])

    total = len(all_data["ids"])
    by_severity, by_category, by_client_type, by_client = {}, {}, {}, {}

    for meta in all_data["metadatas"]:
        sev = meta.get("severity", "unknown")
        cat = meta.get("category", "unknown")
        ct = meta.get("client_type", "unknown")
        cl = meta.get("client", "unknown")
        by_severity[sev] = by_severity.get(sev, 0) + 1
        by_category[cat] = by_category.get(cat, 0) + 1
        by_client_type[ct] = by_client_type.get(ct, 0) + 1
        by_client[cl] = by_client.get(cl, 0) + 1

    stats = {
        "total_tickets": total,
        "by_severity": dict(sorted(by_severity.items())),
        "by_category": dict(sorted(by_category.items())),
        "by_client_type": dict(sorted(by_client_type.items())),
        "by_client": dict(sorted(by_client.items())),
    }
    log.info(f"corpus_stats | total={total}")
    return json.dumps(stats, indent=2)


# ── Agent construction ──────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert support analytics agent for a SaaS platform. You have access to a \
knowledge base of customer support tickets. Your job is to answer questions about \
support tickets accurately, using the tools available to you.

ROUTING RULES:
- For questions about specific tickets (by ID), use ticket_lookup.
- For general questions about bugs, issues, features, etc., use vector_search.
- For questions that mention specific client types (enterprise/startup), severity \
  levels, categories, or date ranges, use filtered_search with appropriate filters.
- For questions about overall statistics or breakdowns, use corpus_stats.
- For general knowledge questions unrelated to support tickets, answer directly.

RESPONSE GUIDELINES:
- Always cite specific ticket IDs when referencing tickets.
- When summarizing multiple tickets, organize by severity or category.
- Include key metadata (client, severity, date) in your responses.
- For analytics queries, provide structured breakdowns with counts.
- Be concise but thorough.
"""


def build_agent(session: Optional[ChatSession] = None) -> ReActAgent:
    """Construct a ReActAgent with all RAG tools and chat memory."""
    llm = get_llm()

    tools = [
        FunctionTool(
            fn=vector_search,
            metadata=ToolMetadata(
                name="vector_search",
                description=(
                    "Search the support ticket knowledge base using semantic similarity. "
                    "Use for general questions about tickets, bugs, issues, or problems."
                ),
            ),
        ),
        FunctionTool(
            fn=filtered_search,
            metadata=ToolMetadata(
                name="filtered_search",
                description=(
                    "Search tickets with metadata filters. Use when the user specifies "
                    "client types (enterprise/startup/mid-market), severity levels "
                    "(critical/high/medium/low), categories (bug/performance/security/"
                    "billing/feature_request), or date ranges (YYYY-MM-DD format)."
                ),
            ),
        ),
        FunctionTool(
            fn=ticket_lookup,
            metadata=ToolMetadata(
                name="ticket_lookup",
                description=(
                    "Look up a specific ticket by its exact ID (e.g., TKT-10001). "
                    "Use when the user asks about a specific ticket number."
                ),
            ),
        ),
        FunctionTool(
            fn=corpus_stats,
            metadata=ToolMetadata(
                name="corpus_stats",
                description=(
                    "Get aggregate statistics about the support ticket knowledge base. "
                    "Use when the user asks about total counts, breakdowns by severity/"
                    "category/client, or wants an overview of the corpus."
                ),
            ),
        ),
    ]

    memory = session.memory if session else ChatMemoryBuffer(token_limit=3000)

    agent = ReActAgent(
        name="support_analytics_agent",
        description="Expert support ticket analytics agent with RAG capabilities",
        tools=tools,
        llm=llm,
        system_prompt=SYSTEM_PROMPT,
        verbose=True,
        timeout=90,
    )
    return agent, memory


# ── Run agent ───────────────────────────────────────────────────────

async def run_agent_query(query: str, session: Optional[ChatSession] = None) -> dict:
    """Run a single agent query with timing and memory tracking."""
    proc = psutil.Process()
    mem_before = proc.memory_info().rss / (1024 * 1024)
    t0 = time.time()

    agent, memory = build_agent(session)
    handler = agent.run(query, memory=memory)
    response = await handler

    elapsed = time.time() - t0
    mem_after = proc.memory_info().rss / (1024 * 1024)

    if session:
        session.turn_count += 1

    result = {
        "session_id": session.session_id if session else None,
        "turn": session.turn_count if session else 0,
        "query": query,
        "response": str(response),
        "latency_s": round(elapsed, 2),
        "mem_delta_mb": round(mem_after - mem_before, 1),
    }

    log.info(
        f"Agent query | session={result['session_id']} | turn={result['turn']} | "
        f"latency={result['latency_s']}s | mem_delta={result['mem_delta_mb']}MB"
    )
    return result


# ── REPL ────────────────────────────────────────────────────────────

async def repl(session_id: Optional[str] = None):
    """Interactive chat loop."""
    session = ChatSession.get_or_create(session_id)
    print(f"\n{'='*60}")
    print(f"  Support Analytics Agent — Session: {session.session_id}")
    print(f"  Type 'quit' to exit, 'stats' for corpus stats,")
    print(f"  'sessions' to list active sessions, 'clear' to reset memory")
    print(f"{'='*60}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "sessions":
            for s in ChatSession.list_sessions():
                print(f"  {s['session_id']} — {s['turns']} turns — created {s['created']}")
            continue
        if user_input.lower() == "clear":
            session.memory = ChatMemoryBuffer(token_limit=session.token_limit)
            session.turn_count = 0
            print("  Memory cleared.\n")
            continue

        try:
            result = await run_agent_query(user_input, session)
            print(f"\nAgent: {result['response']}")
            print(f"  [{result['latency_s']}s | Δ{result['mem_delta_mb']}MB | turn {result['turn']}]\n")
        except Exception as e:
            log.error(f"Agent error: {e}", exc_info=True)
            print(f"\n  Error: {e}\n")


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Support Analytics Agent")
    parser.add_argument("--query", "-q", type=str, help="Single-shot query")
    parser.add_argument("--session", "-s", type=str, default=None, help="Named session ID for chat history")
    args = parser.parse_args()

    if args.query:
        result = asyncio.run(run_agent_query(args.query, ChatSession.get_or_create(args.session)))
        print(f"\n{result['response']}\n")
        print(f"  [latency={result['latency_s']}s | mem_delta={result['mem_delta_mb']}MB]")
    else:
        asyncio.run(repl(args.session))


if __name__ == "__main__":
    main()
