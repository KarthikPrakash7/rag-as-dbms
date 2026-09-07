# ADR 0003: Docker Compose over Kubernetes for orchestration

## Status
Accepted

## Context
The project needs a multi-node Qdrant cluster, several independently
scalable services, and an observability stack -- topologies that Kubernetes
is built for. But it's a single-machine portfolio demo meant to be cloned and
run with one command, not a deployed service.

## Decision
Use Docker Compose, composed from three files chained with `-f`:
`docker-compose.dev.yml` (core services), a `docker-compose.cluster.yml`
overlay (3-node Qdrant), and a `docker-compose.observability.yml` overlay
(otel-collector/Prometheus/Grafana/Jaeger).

## Consequences
- `make dev-up` / `make obs-up` is a far lower barrier to entry than
  requiring a Kubernetes cluster (kind/minikube) to even try the project.
- Chaos testing (Phase 4) uses `docker stop`/`docker start` on a named
  container rather than a Kubernetes-native chaos tool -- a reasonable
  stand-in for "kill a node and watch it fail over" at Compose's scale.
- Horizontal scaling (`docker compose up --scale retrieval=3`) is coarser
  than Kubernetes HPA/autoscaling, but the project's resilience story is
  about failover and replication correctness, not autoscaling policy.
- If this ever needed to run as a real deployed service, the compose files
  would need to become Helm charts/manifests -- an explicit non-goal here.
