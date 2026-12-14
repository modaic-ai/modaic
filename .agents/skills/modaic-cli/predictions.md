# Predictions

Run a System One request from a JSON file:

```bash
modaic predictions create --request request.json
```

The JSON object must contain `model` and `state`. It may also contain
`questions`, `assets`, `revision`, `example_id`, `capture`, and
`reasoning_effort`.

`assets` maps custom string IDs to inline media objects whose IDs can be
referenced anywhere in `state`, `questions[id].instructions`, or
`questions[id].criteria`:

- Image: `{"type": "image", "format": "png" | "jpg" | "jpeg", "data_base64": "..."}`
- Audio (`cloudflare/clef-omni`, up to 4 clips, max 300 s each): `{"type": "audio", "format": "wav" | "mp3", "data_base64": "..."}`
- Video (`cloudflare/clef-omni`, up to 2 clips, max 60 s each, 2 fps + synchronized audio): `{"type": "video", "format": "mp4" | "webm", "data_base64": "..."}`

| Flag | Purpose |
| --- | --- |
| `--request PATH` | Required JSON request body. |
| `--idempotency-key KEY` | Identify a request; ZDR calls do not retain responses for replay. |

Number criteria accept only optional `min` and `max` exact-decimal strings.
Span answers expose `span`, `spans`, and `confidence`. `spans` contains at most
ten disjoint candidates ordered by descending confidence, and `span` is the
first candidate.
