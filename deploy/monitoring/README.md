# GPT-Load Monitoring Templates

Optional Prometheus scrape config and starter alert rules for self-hosted deployments.

## Prerequisites

1. Enable metrics on GPT-Load (`METRICS_ENABLED=true`).
2. Prefer enabling the dedicated admin listener (`ADMIN_PORT=9101`, `ADMIN_HOST=127.0.0.1`) so `/metrics` is not served on the public data port. In containers, `ADMIN_HOST` controls the in-container bind address while Compose `ports` controls host exposure — publish the admin port only to loopback or a protected network, never alongside the public data port.
3. Place the admin `AUTH_KEY` in `/etc/prometheus/gpt-load-auth.key` with mode `0600`. `/metrics` requires control-plane authentication.
4. `ACCESS_QUOTA_RESERVE_OUTPUT_TOKENS` (default `4096`) caps server-side output token reservation per in-flight request; it prevents large client `max_tokens` values from over-reserving quota without altering the actual generation limit.

## Files

- `prometheus.yml`: minimal scrape config targeting `127.0.0.1:9101/metrics`.
- `alerts.yml`: high-signal alert rules for instance reachability, quota checkpoint degradation, dropped request logs, quota settlement faults, SQLite writer waits, and log queue saturation.

## Validate Locally

```sh
promtool check config deploy/monitoring/prometheus.yml
promtool check rules deploy/monitoring/alerts.yml
```
