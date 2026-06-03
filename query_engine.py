"""LlamaIndex RAG query engine over ChromaDB.

Supports metadata filtering, similarity retrieval, and LLM-powered synthesis.
"""

import os, time, json, logging, pathlib, argparse
from typing import Optional
from dotenv import load_dotenv
load_dotenv()

import psutil
import chromadb

from llama_index.core import VectorStoreIndex, Settings, StorageContext
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    FilterOperator,
    FilterCondition,
)
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR    = pathlib.Path(__file__).parent
CHROMA_DIR  = BASE_DIR / "chroma_db"
LOG_DIR     = BASE_DIR / "logs"
COLLECTION  = "support_tickets"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 8        # retrieve 8, rerank down
SIM_CUTOFF  = 0.15     # minimum cosine similarity to keep

LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "query_engine.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("query_engine")

# ── Filterable metadata fields ──────────────────────────────────────
FILTERABLE_FIELDS = {
    "ticket_id":      {"type": "str",  "op": FilterOperator.EQ,  "desc": "Exact ticket ID (e.g. TKT-10001)"},
    "client":         {"type": "str",  "op": FilterOperator.EQ,  "desc": "Client name (e.g. Acme Corp)"},
    "client_type":    {"type": "str",  "op": FilterOperator.EQ,  "desc": "enterprise | mid-market | startup"},
    "category":       {"type": "str",  "op": FilterOperator.EQ,  "desc": "bug | performance | security | billing | feature_request"},
    "severity":       {"type": "str",  "op": FilterOperator.EQ,  "desc": "critical | high | medium | low"},
    "date":           {"type": "str",  "op": FilterOperator.EQ,  "desc": "Ticket date YYYY-MM-DD (exact match)", "field": "date_str"},
    "date_from":      {"type": "epoch", "op": FilterOperator.GTE, "desc": "Tickets on or after YYYY-MM-DD", "field": "date_epoch"},
    "date_to":        {"type": "epoch", "op": FilterOperator.LTE, "desc": "Tickets on or before YYYY-MM-DD", "field": "date_epoch"},
}


def build_metadata_filters(raw_filters: list[str]) -> Optional[MetadataFilters]:
    """Parse CLI filter strings like 'severity=critical' into MetadataFilters."""
    if not raw_filters:
        return None

    filters = []
    for f in raw_filters:
        if "=" not in f:
            log.warning(f"Skipping malformed filter: {f}")
            continue
        key, val = f.split("=", 1)
        key = key.strip()
        val = val.strip()

        if key not in FILTERABLE_FIELDS:
            log.warning(f"Unknown filter field '{key}'. Available: {list(FILTERABLE_FIELDS.keys())}")
            continue

        spec = FILTERABLE_FIELDS[key]
        field_name = spec.get("field", key)
        # Convert date strings to epoch ints for range filters
        if spec["type"] == "epoch":
            from datetime import datetime
            val = int(datetime.strptime(val, "%Y-%m-%d").timestamp())
        filters.append(MetadataFilter(key=field_name, value=val, operator=spec["op"]))

    if not filters:
        return None
    return MetadataFilters(filters=filters, condition=FilterCondition.AND)


# ── Build index & engine ────────────────────────────────────────────
def get_index() -> VectorStoreIndex:
    """Build a LlamaIndex VectorStoreIndex backed by the existing ChromaDB."""
    # Configure embedding model (shared across index)
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    Settings.embed_model = embed_model

    # Groq LLM for synthesis (fast, free tier available)
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if groq_key:
        llm = Groq(model="llama-3.3-70b-versatile", api_key=groq_key)
        Settings.llm = llm
        log.info("Using Groq LLM: llama-3.3-70b-versatile")
    else:
        log.warning("GROQ_API_KEY not set — will return raw retrieved context without LLM synthesis")
        Settings.llm = None

    # Connect to existing ChromaDB
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    chroma_collection = chroma_client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Build index from existing vector store (no re-embedding)
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
    )
    log.info(f"Index loaded — {chroma_collection.count()} vectors in ChromaDB")
    return index


def query_rag(
    query_text: str,
    filters: Optional[MetadataFilters] = None,
    top_k: int = TOP_K,
    synthesize: bool = True,
) -> dict:
    """
    Run a full RAG query: retrieve → (optional rerank) → synthesize.
    Returns dict with answer, sources, latency, and token stats.
    """
    proc = psutil.Process()
    mem_before = proc.memory_info().rss / (1024 * 1024)
    t0 = time.time()

    index = get_index()

    # Build query engine with metadata filters and similarity postprocessor
    postprocessors = [SimilarityPostprocessor(similarity_cutoff=SIM_CUTOFF)]

    query_kwargs = {
        "similarity_top_k": top_k,
        "node_postprocessors": postprocessors,
    }
    if filters:
        query_kwargs["filters"] = filters
        log.info(f"Applying metadata filters: {[(f.key, f.operator, f.value) for f in filters.filters]}")

    if not synthesize or Settings.llm is None:
        # Retrieval-only mode (no LLM)
        retriever = index.as_retriever(**{k: v for k, v in query_kwargs.items() if k != "node_postprocessors"})
        t_retrieve = time.time()
        nodes = retriever.retrieve(query_text)
        retrieve_latency = time.time() - t_retrieve

        results = {
            "mode": "retrieval_only",
            "query": query_text,
            "num_results": len(nodes),
            "retrieve_latency_s": round(retrieve_latency, 3),
            "results": [],
        }
        for node in nodes:
            results["results"].append({
                "score": round(node.score, 4) if node.score else None,
                "text": node.text[:500],
                "metadata": node.metadata,
            })
        elapsed = time.time() - t0
        results["total_latency_s"] = round(elapsed, 3)
        results["mem_delta_mb"] = round(proc.memory_info().rss / (1024 * 1024) - mem_before, 1)
        return results

    # Full RAG with LLM synthesis
    engine = index.as_query_engine(**query_kwargs)
    t_query = time.time()
    response = engine.query(query_text)
    query_latency = time.time() - t_query

    # Gather source info
    sources = []
    for node in response.source_nodes:
        sources.append({
            "score": round(node.score, 4) if node.score else None,
            "source": node.metadata.get("source", "unknown"),
            "ticket_id": node.metadata.get("ticket_id", ""),
            "client": node.metadata.get("client", ""),
            "client_type": node.metadata.get("client_type", ""),
            "category": node.metadata.get("category", ""),
            "severity": node.metadata.get("severity", ""),
            "date": node.metadata.get("date_str", ""),
            "text_preview": node.text[:200],
        })

    elapsed = time.time() - t0
    mem_after = proc.memory_info().rss / (1024 * 1024)

    result = {
        "mode": "rag",
        "query": query_text,
        "answer": str(response),
        "num_sources": len(sources),
        "sources": sources,
        "query_latency_s": round(query_latency, 3),
        "total_latency_s": round(elapsed, 3),
        "mem_before_mb": round(mem_before, 1),
        "mem_after_mb": round(mem_after, 1),
        "mem_delta_mb": round(mem_after - mem_before, 1),
    }

    log.info(
        f"RAG query complete | latency={result['query_latency_s']}s | "
        f"sources={result['num_sources']} | mem_delta={result['mem_delta_mb']}MB"
    )
    return result


# ── CLI ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="RAG Query Engine with metadata filtering")
    parser.add_argument("--query", "-q", type=str, help="Natural language query")
    parser.add_argument("--filter", "-f", action="append", default=[], help="Metadata filter (key=value), repeatable")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"Number of chunks to retrieve (default: {TOP_K})")
    parser.add_argument("--no-llm", action="store_true", help="Retrieval only, skip LLM synthesis")
    parser.add_argument("--list-filters", action="store_true", help="Show available filter fields")
    args = parser.parse_args()

    if args.list_filters:
        print("\nAvailable metadata filters:")
        print("-" * 60)
        for field, spec in FILTERABLE_FIELDS.items():
            print(f"  {field:15s}  {spec['desc']}")
        print(f"\nUsage: --filter severity=critical --filter client_type=enterprise\n")
        return

    if not args.query:
        parser.print_help()
        return

    filters = build_metadata_filters(args.filter)
    result = query_rag(args.query, filters=filters, top_k=args.top_k, synthesize=not args.no_llm)

    # Pretty print
    if result["mode"] == "rag":
        print(f"\n{'='*70}")
        print(f"  QUERY: {result['query']}")
        print(f"{'='*70}")
        print(f"\n{result['answer']}\n")
        print(f"{'─'*70}")
        print(f"  Sources ({result['num_sources']}):")
        for s in result["sources"]:
            print(f"    [{s['score']}] {s['ticket_id']} | {s['client']} ({s['client_type']}) | {s['category']}/{s['severity']} | {s['date']}")
        print(f"{'─'*70}")
        print(f"  Latency: {result['query_latency_s']}s | Memory Δ: {result['mem_delta_mb']}MB")
    else:
        print(f"\n{'='*70}")
        print(f"  QUERY (retrieval only): {result['query']}")
        print(f"{'='*70}")
        for r in result["results"]:
            meta = r["metadata"]
            print(f"\n  [{r['score']}] {meta.get('ticket_id','')} | {meta.get('client','')} ({meta.get('client_type','')}) | {meta.get('category','')}/{meta.get('severity','')} | {meta.get('date_str','')}")
            print(f"    {r['text'][:200]}...")
        print(f"\n{'─'*70}")
        print(f"  Results: {result['num_results']} | Latency: {result['total_latency_s']}s | Memory Δ: {result['mem_delta_mb']}MB")

    print()


if __name__ == "__main__":
    main()
