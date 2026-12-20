# `modaic deployments`

Manage dedicated GPU deployments and stream System One inference over WebSocket for any supported base model or custom repository.

## Commands

| Command | Purpose |
| --- | --- |
| `modaic deployments options` | List supported models, regions, GPUs, concurrency limits, and hourly pricing. |
| `modaic deployments create --workspace <ws> --model <model>` | Create a dedicated deployment (returns deployment ID `dp-...`). |
| `modaic deployments list --workspace <ws>` | List dedicated deployments in a workspace. |
| `modaic deployments get <deployment_id>` | Inspect deployment status, scaling, and endpoint URLs. |
| `modaic deployments update <deployment_id>` | Update name, revision, regions, or scaling settings. |
| `modaic deployments wait <deployment_id>` | Poll until deployment reaches `ready` (or fails/times out). |
| `modaic deployments pause <deployment_id>` | Scale replicas to 0 (`$0/hr` idle) while keeping config and endpoint URL. |
| `modaic deployments resume <deployment_id>` | Resume a paused deployment. |
| `modaic deployments delete <deployment_id>` | Permanently tear down and remove a deployment (also accepts ID from stdin). |
| `modaic deployments events <deployment_id>` | List lifecycle and scaling events. |
| `modaic deployments stream <deployment_id>` | Stream JSONL System One requests from stdin over WebSocket to stdout. |

## Create & Pipeline Example

```bash
ID=$(modaic deployments create \
  --workspace acme \
  --model mo-latest \
  --region us-east \
  --wait \
  --id-only)

cat requests.jsonl | modaic deployments stream "$ID" --drop-policy latest
modaic deployments pause "$ID"   # or: modaic deployments delete "$ID"
```

## Streaming flags & JSONL format

- `--drop-policy fifo|latest` (default `fifo`):
  - `fifo`: answers every request in order (no drops); pipelining requests leverages the deployment's batcher for higher throughput.
  - `latest`: 1-slot coalescing queue — if the GPU is busy when a newer frame arrives, the queued stale frame is evicted with `{"type": "dropped", "id": "...", "superseded_by": "..."}`.
- Each stdin line is a JSON System One request (optionally with `"id"` and `"drop_policy"`).
- Each stdout line is a typed WebSocket event (`"type": "response" | "dropped" | "error"`).
- Stateless WebSocket streaming (`session_cache_enabled: false`, the default) is compatible with ZDR.
