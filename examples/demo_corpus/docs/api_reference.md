# OrbitKV Distributed Cache v2.4 API Reference

OrbitKV v2.4 is a fictional, Raft-backed distributed key-value cache designed for predictable tail latency across edge and core availability zones.

## Plan Limits & Pricing Matrix

Select a cluster profile matching your sustained throughput, memory footprint, and availability requirements:

| Plan Tier | Max Memory | Ops / Sec Limit | P99 Target | Replicas | Snapshot Retention | Monthly Price |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Orbit-Dev | 4 GiB | 10,000 | 8.0 ms | 1 | 24 hours | $29 |
| Orbit-Starter | 16 GiB | 35,000 | 5.0 ms | 2 | 3 days | $99 |
| Orbit-Team | 32 GiB | 80,000 | 3.5 ms | 3 | 7 days | $249 |
| Orbit-Growth | 64 GiB | 160,000 | 2.5 ms | 3 | 14 days | $499 |
| Orbit-Scale | 128 GiB | 320,000 | 1.8 ms | 3 | 30 days | $950 |
| Orbit-Pro | 256 GiB | 640,000 | 1.5 ms | 5 | 45 days | $1,850 |
| Orbit-Burst | 512 GiB | 1,200,000 | 1.2 ms | 5 | 60 days | $3,400 |
| Orbit-Dedicated | 1 TiB | 2,500,000 | 0.9 ms | 5 | 90 days | $6,200 |
| Orbit-Sovereign | 2 TiB | 4,800,000 | 0.8 ms | 7 | 180 days | $11,500 |
| Orbit-Global-Mesh | 4 TiB | 9,500,000 | 0.7 ms | 9 | 365 days | $21,000 |

## SDK Client Examples

### Python Connection Pool Initialization

Use deterministic retry jitter and explicit socket timeouts when opening persistent OrbitKV sessions:

```python
from orbitkv import OrbitClient, RetryPolicy

# Configure bounded retries so transient leader elections never stampede
policy = RetryPolicy(max_retries=4, base_delay_ms=25, jitter="full")
client = OrbitClient(
    endpoints=["kv-eu1.internal:7443", "kv-eu2.internal:7443"],
    tls_verify=True,
    read_timeout_ms=120,
    retry_policy=policy,
)
client.put("session:u901", {"tier": "Orbit-Scale"}, ttl_sec=900)
```

### CLI Cluster Provisioning

Provision a three-node quorum ring using strict TLS mutual authentication:

```bash
orbitctl cluster create prod-ring-01 \
  --tier Orbit-Scale \
  --nodes 3 \
  --mtls-ca /etc/orbitkv/ca.pem \
  --wal-sync-mode every-commit
```

## Troubleshooting Error Codes

### ORB_ERR_4092: Fence Token Stale During Lease Renewal

`ORB_ERR_4092` indicates a client submitted a conditional `compare_and_swap` write with a monotonically older fencing epoch after a shard rebalance. Refresh the shard map with `client.refresh_topology()` and acquire a new lease token before retrying the mutation.

### ORB_ERR_5108: Ring Partition Quorum Degraded

`ORB_ERR_5108` triggers when fewer than `(N // 2) + 1` consensus voters respond to heartbeat probes within `450 ms`. Evict unreachable learners with `orbitctl ring prune-unreachable` instead of disabling strict quorum writes.
