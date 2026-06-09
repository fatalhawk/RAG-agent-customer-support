"""RQ worker tasks for background batch ingestion."""

import os
import redis
from rq import Queue
from ingest import ingest_directory

redis_host = os.environ.get("REDIS_HOST", "localhost")
conn = redis.Redis(host=redis_host, port=6379)
q = Queue("ingestion", connection=conn)


def enqueue_batch_ingest():
    """Enqueue a batch ingestion job."""
    job = q.enqueue(ingest_directory, job_timeout="10m")
    print(f"Enqueued job: {job.id}")
    return job.id


if __name__ == "__main__":
    enqueue_batch_ingest()
