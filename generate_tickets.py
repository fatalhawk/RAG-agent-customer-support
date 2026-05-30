"""Generate 20 synthetic customer support tickets for testing."""
import pathlib, random, datetime

TICKETS_DIR = pathlib.Path(__file__).parent / "tickets"
TICKETS_DIR.mkdir(exist_ok=True)

CATEGORIES = ["bug", "feature_request", "performance", "security", "billing"]
SEVERITIES = ["critical", "high", "medium", "low"]
CLIENTS = [
    ("Acme Corp", "enterprise"), ("GlobalTech", "enterprise"),
    ("MegaSoft", "enterprise"), ("StartupXYZ", "startup"),
    ("DevHouse", "mid-market"), ("CloudNine", "enterprise"),
    ("DataFlow Inc", "enterprise"), ("QuickServe", "mid-market"),
    ("NanoSystems", "startup"), ("InfraMax", "enterprise"),
]

TICKETS = [
    {
        "title": "Database connection pool exhaustion under load",
        "category": "bug", "severity": "critical",
        "body": (
            "We are experiencing database connection pool exhaustion during peak hours "
            "(9 AM - 11 AM EST). The application server runs out of available connections "
            "after approximately 500 concurrent users. Error logs show 'ConnectionPoolExhausted' "
            "exceptions. This has caused three production outages this week. Our database is "
            "PostgreSQL 15.2 running on AWS RDS r6g.xlarge. The connection pool is configured "
            "with max_connections=100 and idle_timeout=300s. We suspect the issue is related to "
            "long-running queries in the analytics module that hold connections for 30+ seconds."
        ),
    },
    {
        "title": "Authentication service returning 503 intermittently",
        "category": "bug", "severity": "critical",
        "body": (
            "Our SSO integration with your authentication service has been failing intermittently "
            "since the v4.2 release last Tuesday. Users report being unable to log in approximately "
            "20% of the time. The auth service returns HTTP 503 with body 'Service Temporarily "
            "Unavailable'. This affects all our 2,500 enterprise users. We've confirmed the issue "
            "is not on our side - our load balancer health checks to your auth endpoint show "
            "degraded response times (p99 went from 200ms to 4.5s). Attached are HAR files and "
            "our nginx access logs for the affected period."
        ),
    },
    {
        "title": "API rate limiting not respecting enterprise tier quotas",
        "category": "bug", "severity": "high",
        "body": (
            "Our enterprise plan should allow 10,000 API calls per minute, but we're being "
            "rate-limited at 1,000 calls/min, which is the standard tier limit. This started "
            "after your platform migration on May 28. Our API key is correctly configured with "
            "the enterprise scope. The X-RateLimit-Limit header confirms we're hitting a 1000/min "
            "cap. This is blocking our ETL pipeline which processes 5,000 records per batch. "
            "Account ID: ENT-4492. Please escalate immediately."
        ),
    },
    {
        "title": "Memory leak in real-time notification service",
        "category": "bug", "severity": "high",
        "body": (
            "The WebSocket-based real-time notification service is leaking memory. RSS grows from "
            "512MB to 8GB over a 24-hour period, at which point the OOM killer terminates the "
            "process. We've profiled the service and found that disconnected client sessions are "
            "not being properly cleaned up - the session objects remain in the in-memory store. "
            "This affects approximately 150 notification channels. We're currently restarting "
            "the service every 12 hours as a workaround. Node.js v20.11, ws library v8.16."
        ),
    },
    {
        "title": "Data export CSV files contain corrupted Unicode characters",
        "category": "bug", "severity": "medium",
        "body": (
            "When exporting customer data to CSV, records containing non-ASCII characters "
            "(Japanese, Korean, Arabic) are being corrupted. The exported file appears to use "
            "Latin-1 encoding instead of UTF-8. This affects our APAC operations team who need "
            "to process reports with CJK characters daily. The issue is reproducible with any "
            "dataset containing multi-byte characters. Export endpoint: /api/v2/export/csv. "
            "We've verified our import pipeline handles UTF-8 correctly, so the issue is "
            "in your export service."
        ),
    },
    {
        "title": "Dashboard load time regression after v5.0 upgrade",
        "category": "performance", "severity": "high",
        "body": (
            "After upgrading to v5.0, our main analytics dashboard takes 45 seconds to load, "
            "up from 3 seconds in v4.9. Chrome DevTools shows the /api/v2/analytics/summary "
            "endpoint is taking 38 seconds to respond. The response payload grew from 200KB to "
            "12MB - it appears the new version is returning raw event data instead of pre-aggregated "
            "summaries. This is affecting 200+ users in our analytics team. We need an option to "
            "return aggregated data or support pagination. Current dataset: 2.3M events/day."
        ),
    },
    {
        "title": "Search indexing queue backed up by 6 hours",
        "category": "performance", "severity": "critical",
        "body": (
            "Our search index is lagging 6 hours behind real-time. New tickets and articles "
            "aren't searchable until hours after creation. The indexing queue shows 450,000 "
            "pending items. We traced the bottleneck to the embedding generation step which is "
            "processing only 50 documents/second instead of the expected 500/sec. The ML model "
            "serving endpoint is healthy but the batch size appears to be set to 1 instead of "
            "the optimal 64. This is a regression from your last infrastructure update."
        ),
    },
    {
        "title": "Request for multi-tenant data isolation audit report",
        "category": "security", "severity": "high",
        "body": (
            "As part of our SOC 2 Type II compliance audit, we need a detailed report on how "
            "tenant data is isolated in your multi-tenant architecture. Specifically: (1) How is "
            "data partitioned at the database level? (2) Are encryption keys per-tenant or shared? "
            "(3) What access controls prevent cross-tenant data access? (4) How are tenant-scoped "
            "API tokens validated? Our auditor requires this by end of month. Account: ENT-4492."
        ),
    },
    {
        "title": "OAuth token refresh fails silently, users logged out",
        "category": "bug", "severity": "critical",
        "body": (
            "Users are being silently logged out after exactly 1 hour (token expiry). The OAuth "
            "refresh token flow is failing with a 400 error: 'invalid_grant'. This started after "
            "your IdP certificate rotation on June 1. The refresh tokens issued before the rotation "
            "appear to be invalidated. We have 800+ active sessions affected. Temporary fix: users "
            "re-login manually, but this is unacceptable for our 24/7 operations team. OAuth client "
            "ID: cli_ent_9f8e7d. Please provide an ETA for fix."
        ),
    },
    {
        "title": "Feature request: Custom webhook retry policies",
        "category": "feature_request", "severity": "medium",
        "body": (
            "We need the ability to configure custom retry policies for webhook deliveries. "
            "Currently, your system retries 3 times with exponential backoff (1s, 5s, 25s). "
            "For our use case, we need: (1) Configurable max retries (up to 10), (2) Custom "
            "backoff intervals, (3) Dead letter queue for failed webhooks, (4) Ability to "
            "replay failed webhooks from the dashboard. We process 50,000 webhook events/day "
            "and the current retry policy causes data loss for transient failures. This is a "
            "blocker for our payment reconciliation workflow."
        ),
    },
    {
        "title": "Billing discrepancy - charged for deleted resources",
        "category": "billing", "severity": "high",
        "body": (
            "We deleted 15 compute instances on May 15, but our June invoice still shows charges "
            "for all 15 instances for the full billing period. The deletion was confirmed via API "
            "response (HTTP 204) and the instances no longer appear in our dashboard. Total "
            "overcharge: $4,200. Deletion request IDs: DEL-20260515-001 through DEL-20260515-015. "
            "Please investigate and issue a credit. This is the second billing discrepancy in "
            "3 months - we need assurance this won't recur."
        ),
    },
    {
        "title": "Kubernetes pod crash loop in scheduler service",
        "category": "bug", "severity": "critical",
        "body": (
            "The scheduler service pods are in CrashLoopBackOff state on our managed Kubernetes "
            "cluster. The crash occurs during startup when the service tries to acquire a distributed "
            "lock via Redis. Error: 'CROSSSLOT Keys in request don't hash to the same slot'. This "
            "started after Redis was upgraded from standalone to cluster mode. All 3 scheduler "
            "replicas are affected. No scheduled jobs have run for 4 hours. This is blocking "
            "our nightly data processing pipeline which handles 500GB of data."
        ),
    },
    {
        "title": "GraphQL subscription memory usage spikes to 32GB",
        "category": "performance", "severity": "high",
        "body": (
            "Our GraphQL gateway's memory usage spikes to 32GB when more than 1,000 concurrent "
            "subscriptions are active. Heap dumps show large arrays of undelivered messages being "
            "buffered in memory for slow consumers. We need: (1) Configurable per-subscription "
            "buffer limits, (2) Backpressure mechanism to drop/skip messages for slow consumers, "
            "(3) Metrics for subscription health monitoring. Current setup: Apollo Server v4, "
            "Node.js v20, running on k8s pods with 4GB memory limit."
        ),
    },
    {
        "title": "SSL certificate auto-renewal failing for custom domains",
        "category": "bug", "severity": "high",
        "body": (
            "Auto-renewal of SSL certificates for custom domains is failing. We have 12 custom "
            "domains configured, and 8 of them have certificates expiring in 5 days. The renewal "
            "logs show 'DNS-01 challenge failed: SERVFAIL' for all affected domains. Our DNS is "
            "hosted on Cloudflare and the API token has the correct Zone:DNS:Edit permissions. "
            "This worked correctly for the last 6 renewal cycles. We suspect a change in your "
            "ACME client configuration. Please fix urgently before certificates expire."
        ),
    },
    {
        "title": "Feature request: Role-based access control for API keys",
        "category": "feature_request", "severity": "medium",
        "body": (
            "We need granular RBAC for API keys. Currently, API keys are all-or-nothing - they "
            "either have full access or none. We need: (1) Read-only API keys for monitoring, "
            "(2) Scoped keys limited to specific endpoints/resources, (3) Time-limited API keys "
            "for contractors, (4) Audit log of API key usage per key. Our security team won't "
            "approve production deployment without this. We have 45 developers and each needs "
            "different access levels. Competitor X already offers this feature."
        ),
    },
    {
        "title": "Elasticsearch query timeout on aggregation queries",
        "category": "performance", "severity": "medium",
        "body": (
            "Complex aggregation queries against our log index are timing out after 30 seconds. "
            "The problematic queries involve date_histogram with 15+ sub-aggregations across "
            "indices spanning 90 days (approximately 2TB of data). We've already optimized our "
            "mappings and added doc_values. The cluster has 5 data nodes (each 64GB RAM, 2TB SSD). "
            "We suspect the shard configuration (currently 1 primary + 1 replica per index) needs "
            "optimization. Can you provide guidance on optimal shard sizing for our workload?"
        ),
    },
    {
        "title": "Webhook payload signature verification failing after key rotation",
        "category": "security", "severity": "critical",
        "body": (
            "After rotating our webhook signing key via the dashboard, all incoming webhook "
            "signature verifications are failing. The X-Signature header is present but the HMAC "
            "doesn't match. We've confirmed we're using the new key from the dashboard. The issue "
            "appears to be that your system is still signing payloads with the old key. This is a "
            "critical security issue - we can't accept webhooks without verified signatures. "
            "We've had to disable signature verification temporarily which violates our security "
            "policy. 30,000 webhooks/day are affected."
        ),
    },
    {
        "title": "File upload API returns success but files are not persisted",
        "category": "bug", "severity": "high",
        "body": (
            "The /api/v2/files/upload endpoint returns HTTP 200 with a valid file ID, but the "
            "file is not actually stored. Subsequent GET requests to /api/v2/files/{id} return "
            "404. This happens approximately 30% of the time. We suspect a race condition in the "
            "storage backend - the API responds before the async write to S3 completes. When it "
            "works, files appear after a 2-5 second delay. This is blocking our document "
            "processing pipeline. We're uploading PDFs averaging 5MB each, 200 files/hour."
        ),
    },
    {
        "title": "Feature request: Batch operations API for bulk updates",
        "category": "feature_request", "severity": "medium",
        "body": (
            "We need a batch operations API to perform bulk updates efficiently. Currently, "
            "updating 10,000 records requires 10,000 individual API calls, taking 45 minutes "
            "and frequently hitting rate limits. We need: (1) POST /api/v2/batch with array of "
            "operations, (2) Async processing with status polling, (3) Partial failure handling "
            "with per-item error reporting, (4) Support for mixed operation types (create, update, "
            "delete) in single batch. Our competitors support batch sizes of 1000+ items."
        ),
    },
    {
        "title": "Audit log entries missing for admin actions",
        "category": "security", "severity": "high",
        "body": (
            "We discovered gaps in the audit log - several admin actions (user deletion, role "
            "changes, API key creation) from the past week are not recorded. The audit log shows "
            "entries for login events but critical mutation events are missing. This is a "
            "compliance violation for our SOC 2 certification. We need: (1) Confirmation of "
            "what events are missing, (2) Recovery of the missing audit entries if possible, "
            "(3) Root cause analysis, (4) Assurance this won't happen again. Our compliance "
            "officer requires a formal incident report within 5 business days."
        ),
    },
]

def generate():
    base = datetime.datetime(2026, 6, 1, 8, 0, 0)
    for i, t in enumerate(TICKETS):
        client, tier = random.choice(CLIENTS)
        ts = base + datetime.timedelta(hours=random.randint(0, 120), minutes=random.randint(0, 59))
        content = (
            f"Ticket ID: TKT-{10001 + i}\n"
            f"Date: {ts.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Client: {client} ({tier})\n"
            f"Category: {t['category']}\n"
            f"Severity: {t['severity']}\n"
            f"Title: {t['title']}\n"
            f"{'=' * 60}\n\n"
            f"{t['body']}\n\n"
            f"---\n"
            f"Submitted by: support@{client.lower().replace(' ', '')}.com\n"
            f"Environment: Production\n"
            f"Affected Users: {random.choice([50, 150, 500, 800, 2500])}\n"
        )
        fname = f"TKT-{10001 + i}_{t['category']}_{t['severity']}.txt"
        (TICKETS_DIR / fname).write_text(content)
    print(f"Generated {len(TICKETS)} tickets in {TICKETS_DIR}")

if __name__ == "__main__":
    generate()
