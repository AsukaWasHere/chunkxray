# OrbitKV v2.4 Operations Runbook

This runbook documents production deployment guardrails, snapshot recovery workflows, and latency tuning for OrbitKV clusters.

## Write-Through NVMe Persistence Tuning

Enabling synchronous WAL flushing on dual PCIe Gen4 NVMe drives mirrors every accepted mutation onto non-volatile storage before sending an acknowledgement to the caller. Keeping hot entries resident on local NVMe prevents cold-cache storms and keeps read tail latency bounded immediately after unexpected daemon restarts.

Set `wal_flush_batch_us = 150` and dedicate an isolated I/O scheduler queue (`none` or `kyber`) so background compaction never starves foreground client reads.

## Rolling Back a Corrupted Cluster Snapshot

If an upstream schema migration writes malformed keys across shards, operators can revert the cluster ring to an earlier healthy point in time using immutable epoch checkpoints archived on object storage. Verify checksum manifests first, drain ingress traffic at the proxy tier, and execute `orbitctl snapshot restore --epoch <id> --verify-crc32c` across all voters prior to reopening client ports.

## Split-Brain Quarantine Procedure

### Isolating Flapping Availability Zones

When inter-zone packet loss exceeds 8% for thirty consecutive seconds, remove the degraded zone from active read routing using `orbitctl az drain --zone az-west-2 --reason packet-loss`. Keeping the isolated nodes out of the consensus group stops unnecessary Raft election churn and stabilizes commit latency across the healthy majority.

### Evicting Orphaned Consumer Leases

Stale webhook workers can leave zombie advisory locks behind after hard process crashes. Query idle holders older than `300s` with `orbitctl locks list --stale` and release them cleanly rather than flushing the whole keyspace.

## Telemetry Alert Thresholds

| Signal Name | Warning Threshold | Critical Threshold | Automated Mitigation |
| :--- | :--- | :--- | :--- |
| `orbit_raft_commit_p99_ms` | 4.5 ms | 12.0 ms | Throttle bulk backfill rate |
| `orbit_slab_fragmentation_pct` | 18% | 30% | Trigger online page defrag |
| `orbit_wal_queue_depth` | 256 ops | 1024 ops | Shed non-critical analytics writes |
| `orbit_clock_skew_ms` | 15 ms | 40 ms | Pause distributed lease grants |
