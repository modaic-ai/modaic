---
name: modaic-python-sdk
description: Use the Modaic Python HTTP SDK to define prediction questions, run inference, manage custom models and examples, and start or monitor instruction optimization and batch prediction jobs. Covers synchronous and asynchronous clients and typed Pydantic responses.
---

# Modaic Python SDK

Modaic never trains on user inputs or question prompts. This applies whether ZDR is on or off. With ZDR enabled, covered inference requests retain no inputs, question prompts, or outputs.

Modaic hosts its own models in the United States. Modal is its sole inference compute subprocessor and has a ZDR agreement for covered inference. Modaic does not send inference inputs or question prompts to third-party model APIs or share them for third parties’ own use. Affected workspace owners receive subprocessor change notices by email. Under the DPA, notice is sent seven days before a new provider handles customer personal data.

Use `mo-2.1` to select Mo 2.1 explicitly. The `mo-latest` inference alias resolves to `mo-2.1`. Use `cloudflare/clef-omni` for multimodal Noul, Choice, and Score inference across text, images, audio, and video. Use a base model ID for [Model APIs](https://docs.modaic.dev/docs/model-apis/overview) and a workspace/model path for [serverless inference](https://docs.modaic.dev/docs/inference/overview).

Choose a fine-tuning base from the [managed training catalog](https://docs.modaic.dev/docs/models/supported-models). Both `head_only` and `lora` support Noul, Choice, and Score. Mo 2.1 also trains on Text, Number, Datetime, and Box, including mixed classification and extraction examples up to 32,768 tokens. D3 Ultra adds Box and Track, and the Perplexity Decider v1.3 models add Locate. Span is an inference output, not a fine-tuning label.

Install with Python 3.11+ using `uv add modaic` or `python -m pip install modaic`.
Read [quickstart.py](quickstart.py) for an executable typed-questions example.
Prefer primitive annotations (`Choice[Literal[...]]`, `Noul`, `Number`, `Text`,
`Score`, `Span`, `Datetime`, `Date`, `Time`, `Box`) for named answer objects.
Native annotations below remain supported for value extraction.


## Model discovery

Use `client.models.list()` to check model capabilities. Show `display_name` and send `model_id` in requests. Check `model_api_supported` for direct calls, `is_custom` and `serverless_supported` together for custom inference, and `training_supported` for fine-tuning. Training-only models cannot serve predictions on Modaic.

## Configuration

Use `MODAIC_API_KEY` or `Modaic(api_key=...)`; never embed real keys in code.
`timeout` is in seconds. Use a context manager to close the HTTP client.

Typesafe System One HTTP requests can migrate without changing state or
questions: use a Modaic key and endpoint, create a saved model, and set
`model` to its `workspace/slug`. Core answers/usage stay compatible.
For URL-joining details when retaining a Typesafe client, see `modaic-api`.
Use `predictions.create` for inference.

## Interactive CLI authentication

The Python package includes `modaic login --workspace acme` and
`modaic login --headless`. `--workspace` binds the refreshable CLI session to
the account's personal workspace or an organization after verifying membership;
omit it for an unbound personal session.
Match the terminal code and device before approving a request the user started.
Browser sessions authenticate CLI commands only; library clients, CI, and
deployed services use API keys. CLI credential precedence is `MODAIC_API_KEY`,
then a stored API key from `modaic login --token-stdin`, then the browser profile selected by
`MODAIC_PROFILE`. Auth subcommands require an explicit `--profile` for
non-default profiles. OS keyring is the default; `--storage file` is an
explicit POSIX plaintext fallback with private permissions, unsupported on Windows.
Never expose session files, access tokens, refresh tokens, or API keys in
output, logs, prompts, or commits. See https://docs.modaic.dev/docs/cli.

## Predictions and questions

```python
from modaic import Modaic, Noul, Choice, Score

with Modaic() as client:
    result = client.predictions.create(
        model="mo-latest",
        state={"description": "Waterproof hiking boots, size 42"},
        questions={
            "outdoor": Noul(instructions="Is this product intended for outdoor use?"),
            "department": Choice(
                criteria={
                    "apparel": "Clothes and footwear",
                    "electronics": "Electronic devices",
                    "other": "Other products",
                }
            ),
            "specificity": Score(
                criteria=[
                    "No identifiable product",
                    "Product category only",
                    "Specific product with useful details",
                ]
            ),
        },
        idempotency_key="catalog-item-42-v1",
    )
    print(result.choices["department"].choice)
```

Question objects and dictionaries can be mixed. Accept them in
`predictions.create`, `models.create`, and `models.update`. `Choice`
requires at least one option with nonempty keys; `Score` requires at least
one ordered level. Score values can be fractional and use zero-based levels.
Instructions are optional JSON, including null. `state` accepts JSON values,
including false, zero, lists, and null; do not silently replace falsy values.

Direct inference needs no saved model. Saved model paths use
`workspace/slug`, for example `acme/support-priority`. A task-specific model
has saved questions and must be called without request questions; passing
questions returns `task_specific_model_questions_forbidden`. A general model
has no saved questions and must be called with questions; omitting them
returns `questions_required` (422).
Pass `revision` explicitly on a prediction to pin a version.

## Typed responses

Subclass `PredictionResponse` (a Pydantic model), with fields typed
`NoulAnswer`, `ChoiceAnswer`, or `ScoreAnswer`, and pass it as
`response_model=YourResponse`. This validates the response locally; it does
not change the questions sent to the API. Use `Field(alias="question-id")`
for non-identifier question names. Keep response metadata names reserved.

`response_model` accepts any Pydantic model. A plain `BaseModel` declaring
its own shape works, including a nested `answers` model; Pydantic drops the
fields it does not declare, and none of the `PredictionResponse` extras
(`request_id`, the typed views) are added. Prefer `PredictionResponse` unless
the caller wants to own the whole schema. `BaseModel` itself is rejected.

Responses retain `answers`, typed `nouls`/`choices`/`scores` maps,
`usage`, and optional capture metadata. `request_id` comes from the HTTP
header and is excluded from `model_dump()`. Missing or mistyped required
answers raise `ModaicConnectionError`.

## Models and bound resources

```python
with Modaic() as client:
    model = client.models.create(
        workspace="acme",
        slug="support-priority",
        model="mo-latest",
        questions={"urgent": Noul(instructions="Does this require urgent action?")},
    )
    result = model.predictions.create(state="The production checkout is unavailable.")
    examples = model.examples.list(page=1, page_size=20)
    jobs = model.jobs.batch_predictions.list()
```

Creation requires a base `model` and accepts an optional question schema
directly; omit questions to create a general model. Do not assemble model files.
The create response has a workspace slug string. `models.get(workspace=...,
model=...)` returns a model whose `workspace` is an entity object and whose
`configuration` carries the saved `model` and `questions` (None only when
the model has no manifest yet). Do not change one response shape to match
the other. `models.update` with questions identical to the stored ones is a
no-op that succeeds: `commit.commit_sha == commit.previous_sha` and the
checkpoint is unchanged. Compare `configuration.questions` first to skip
the call, and never catch a 500 as "already up to date".

If `configuration.checkpoint > 0`, instruction optimization has rewritten the questions.
`models.update(..., questions=...)` with different questions raises
`ModaicAPIError` with `code == "optimized_instructions_would_be_discarded"` (409) rather
than reverting the model. Keep optimized instructions by omitting `questions`;
pass `discard_optimized_instructions=True` only when the user explicitly wants to replace
them and reset the checkpoint.

`models.get(...).commit.commit_sha` is the default branch head. Pass it as
`expected_head_sha=` to `models.update`; a stale value raises
`ModaicAPIError` with `code == "expected_head_mismatch"`. Version control
on `client.models`: `list_branches`, `create_branch(name=, source_ref=)`,
`delete_branch`, `list_commits(branch=)`, `list_tags`,
`create_tag(name=, commit_sha=)`, `delete_tag`, and
`rollback(branch=, target_commit_sha=, expected_head_sha=, message=)`. Tag
an instruction optimization result commit and use the tag as `revision`; restore an
overwritten version with `rollback`, not by re-committing prompt text.

Models from create/get/update bind `predictions`, `examples`, and `jobs`.
Bound calls omit the model path. Keep their originating client open.
Top-level `client.examples`, `client.batch_predictions`, and
`client.instruction_optimizations` methods take `workspace/model` for collection calls.
Example item calls (`get`, `annotate`, `list_predictions`) take only the globally
unique example ID.

`model.examples`: `ingest(examples=[...])`, `list`, `get`,
`annotate`, `list_predictions`. Examples carry `state` and optional
`annotation={"ground_truth": {...}}`.
Ground truth may contain false or zero. Ingesting a labeled example alone
does not run inference. The returned annotation carries a `split` the
service assigns and preserves; it is not an input, so do not curate
train/test membership yourself. Nested `latest_prediction` is optional and does not
require an `example_id`; history records have their own shape.

## Jobs

`model.jobs.batch_predictions.create` requires `idempotency_key` and exactly
one of `example_ids`, `examples`, or `scope="all"`. Explicit lists have
1–1,000 examples. The default branch is main.

`model.jobs.instruction_optimizations.create` requires `training_file` and
`idempotency_key`. Upload a validated dataset in the model's workspace first.
Optional `validation_file` and `eval_only_dataset` replace the validation and
held-out evaluation partitions. Branch defaults to main; omit
`source_commit_sha` to resolve its head at creation. Omit `max_metric_calls`
for automatic budget sizing. Optional reflection settings are
`reflection_model`, `reflection_minibatch_size`, and `seed`.

Top-level `client.instruction_optimizations.create(model="mo-latest",
destination="acme/support-priority", training_file="triage-labels",
idempotency_key="support-optimize-v1")` also supports base models with a saved
destination. Use `model="acme/support-priority"` without destination to update
an existing saved model. All dataset rows share one question set with nonempty
text instructions and hard labels: Noul 0/1, keyed Choice option, or ordered
Score index. Training, validation, and held-out evaluation must be nonempty,
with disjoint inputs/groups. Files are limited to 64 MiB combined. Stored
examples are not consumed, and completion does not trigger batch predictions.

Use top-level job resources for `get(id)`, `wait(id)`, `cancel(id)`;
instruction optimization also exposes `logs(id)`. `wait(..., progress=True)` renders tqdm.
It returns terminal failed/cancelled jobs too: check `status` and `error`.
A wait timeout does not cancel the job. Instruction optimization progress is stage/budget
usage, not an overall completion percentage. Progress is opt-in terminal IO.

## Async and retries

Put images in JSON `state` as
`{"type": "image_url", "image_url": {"url": "https://..."}}` or use a
`data:image/...;base64,` URL. `mo-latest` accepts up to four images
(PNG, JPEG, GIF, or WebP, 20 MB each). No separate image parameter is needed.

For audio and video inference on `cloudflare/clef-omni` (or custom models fine-tuned from it), pass named inline `assets` (`AudioAsset`, `VideoAsset`, `ImageAsset`, or plain dicts) with raw padded base64 in `data_base64`, and place each asset ID anywhere in `state`, `questions[id].instructions`, or `questions[id].criteria`:

- Audio: `{"type": "audio", "format": "wav" | "mp3", "data_base64": "..."}` (up to 4 clips, max 300 s each).
- Video: `{"type": "video", "format": "mp4" | "webm", "data_base64": "..."}` (up to 2 clips, max 60 s each; sampled at 2 fps with synchronized audio when present).

You can also embed inline data-URL content blocks in `state` (`{"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,..."}}`, `{"type": "input_audio", "input_audio": {"data": "...", "format": "wav" | "mp3"}}`, or `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`). Audio and video inputs require `cloudflare/clef-omni`.

`AsyncModaic` has the same resource names, arguments, and typed responses.
Use `async with` and await every network method. Type names and public
Python parameters use snake_case.

`predictions.create` calls `POST /systemone`. Reuse an explicit idempotency
key only for the exact same request. For `409 decision_in_progress`, the
SDK retries a keyed prediction at most five times with bounded backoff.
Synchronous base-model and custom-model inference use ZDR by default on all
workspaces and plans. Capture defaults off. Idempotency keys do not retain
responses for replay on these calls: retries are independent and may incur
usage again. Explicit capture on a custom-model call opts into stored
examples/predictions and normal replay behavior; model sampling still applies.
Saved instructions in a custom model, saved adapters, uploaded datasets, explicit examples/annotations,
batch jobs, training, and optimization are outside ZDR. Uploaded datasets
remain until explicitly deleted. See
[Zero Data Retention](https://docs.modaic.dev/docs/api/zero-data-retention).
Other conflicts are not automatically retried. Capture may become visible
shortly after a successful response; do not make inference wait for history.

HTTP errors raise `ModaicAPIError` with `status_code`, `code`,
`request_id`, `details`, and `body`. Network/parsing errors raise
`ModaicConnectionError`; timeouts raise `ModaicTimeoutError`.

## Datasets and fine-tuning


Use `client.uploads` for resumable datasets, eval-only datasets,
and artifacts. Prefer `upload_file(workspace, path, name=, kind=...)` for a new local file: it computes the
whole-file SHA-256, creates the session, streams server-sized parts, confirms
receipts, completes, and waits for validation. Pass `wait_for_validation=False`
for an asynchronous return and `progress=` for byte progress. It makes a
best-effort cancellation if transfer fails before completion.
`create(workspace, kind=, sha256=, size_bytes=, name=, repos=)` creates a session;
`upload_part(workspace, id, part_number=, data=)` hashes one bytes chunk, uploads it with
the file-scoped grant, and confirms its receipt. Then call `complete` and poll
`get` or `wait` until validation is terminal. `datasets` provides
`list`, `get`, `update`, and `download`; `list` accepts a `glob` filter and
`update` replaces repository links and/or the description. Dataset names are
unique across all kinds, so get/download do not take a kind.

Use `client.fine_tunes.create` with `training_file` and
`training_type="head_only" | "lora"`. When starting from a base model, supply `destination`. The JSONL dataset supplies `instructions`, `type`, `criteria`,
and `answer` on each inline question; rows do not contain partition labels.
Pass `validation_file` and `eval_only_dataset` to use separate uploaded files.
When either is omitted, the API selects that partition deterministically from
the training file. For Mo 2.1 image training, use LoRA. Supply named PNG/JPEG/WebP assets
with raw base64 in `data_base64` and reference their IDs in the input.
This applies to training, validation, and evaluation files. Referenced
image URLs are rejected with `fine_tune_image_url_unsupported`.
Training controls are passed in the `controls` mapping. LoRA
also accepts `lora_r` (maximum 64), `lora_alpha` (maximum 128), and
`lora_dropout`; trainable modules are not configurable. Use `list`, `get`,
`logs`, `cancel`, and `wait` for jobs. Successful training publishes a normal
model commit. Invoke `workspace/model` for main or
`workspace/model@<full-commit-sha>` to pin it.


See https://docs.modaic.dev/docs/sdks/jobs/fine-tuning for dataset requirements.

## Typed questions and nullable answers

Pass a `Questions` class as `questions` to infer requests from field
annotations and receive an instance of that class. Sync, async, and
model-bound predictions support the same interface. No `response_model` is needed.

```python
from datetime import date
from typing import Literal
from modaic import Modaic, Question, Questions


class Review(Questions):
    country: Literal["fr", "us"] | None = Question(
        instructions="Which country is the address in?",
        criteria=["France", "United States"],
    )
    relevant: bool = Question(instructions="Is this address relevant?")
    count: int = Question(instructions="How many locations?", min=0)
    price: float = Question(instructions="What is the price?", min=0)
    published: date = Question(instructions="What is the publication date?", format="YYYY-MM-DD")
    summary: str | None = Question(instructions="Summarize the address.", nullable=0.8)


with Modaic() as client:
    result = client.predictions.create(
        model="mo-latest",
        state={"address": "Paris, France"},
        questions=Review,
    )
    print(result.country)  # "fr", "us", or None; result is typed as Review.
```

String `Literal` annotations produce Choice questions; criteria lists correspond
to literal keys in order, and criteria dictionaries must match those keys.
`bool` produces Noul and returns `True` at probability >= 0.5. `str` produces
Text. `int` and `float` produce Number. Optional Number `min` and `max` bounds
are sent as exact decimal strings; Number does not accept `step`.
`date`, `datetime`, and `time` use the native datetime primitive with type-based format defaults.
An `int` with a criteria list produces Score instead; typed Score fields round to
the nearest integer (ties to even). Existing dictionary Score answers retain
their fractional values.

`T | None` automatically adds an answerability Noul with threshold 0.5.
`Question(nullable=0.8)` enables nullability or overrides that default. It also
works without `| None`, but include the union for accurate editor types.
Thresholds must be finite numbers in [0, 1]; equality accepts the answer.

Existing question dictionaries and explicit `response_model` validation still
work. For dictionaries, use `question.nullable()`, `question.nullable(0.8)`,
`question | None`, or `Nullable(question, threshold=0.8)`. A rejected answer is
`None` in `result.answers`; a named response field should allow `None` too.
`Text` and `Number` constructors are also available for dictionary questions.
`QuestionLike` describes supported question inputs for explicit annotations.

Nullable composition adds a Noul alongside the original question in one HTTP
request, then removes the helper answer and applies nullability before response
validation. Missing or malformed gates raise `ModaicConnectionError`.
`__modaic_answerable_<question-id>` is reserved for each generated gate; explicit
collisions fail before HTTP. Gates count as additional questions and both
questions run, even when the final answer is null.

`Questions` classes and nullable wrappers are request-local features of
`predictions.create`; they are not saved-model configuration. Captured API history
contains the original answers and helper Nouls, rather than the SDK's projected
values. `Questions` cannot be combined with `response_model`.


### Native dates, times, text, and spans

```python
from datetime import date, datetime, time
from modaic import Question, Questions, SpanAnswer


class Document(Questions):
    published: date = Question(instructions="Publication date?")
    event: datetime | None = Question(instructions="Event time?")
    opening: time = Question(instructions="Opening time?")
    month: str = Question(instructions="Which month?", format="YYYY-MM")
    summary: str = Question(instructions="Summarize the document")
    quote: SpanAnswer = Question(instructions="Find the exact supporting passage")
```

Native `date`, `time`, and `datetime` annotations default to `YYYY-MM-DD`,
`HH:MM`, and `YYYY-MM-DDTHH:MM`, respectively, including nullable annotations.
Explicit `format` overrides these defaults. String fields with `type="datetime"`
still require an explicit format; public datetime classes supply their own defaults.
The selected format is sent as `criteria.format` on a native `datetime` question.
Supported formats: `YYYY`, `YYYY-MM`, `YYYY-MM-DD`,
`HH`, `HH:MM`, `HH:MM:SS`, `YYYY-MM-DDTHH`, `YYYY-MM-DDTHH:MM`,
`YYYY-MM-DDTHH:MM:SS`. No timezone suffixes or offsets are supported.
`date` requires the full date; `datetime` requires date plus time; `time`
requires a time-only pattern. These return native Python objects without a
timezone. Use `str` with `format` to preserve partial dates without inventing
missing fields. Missing lower time components become zero in native objects.
Invalid formats fail before HTTP; malformed or calendar-invalid answers fail
response validation. Python cannot represent year zero in native date objects;
use a string field if year zero must be preserved.

`str` without format produces Text. `SpanAnswer` produces a native `span`
question and returns `.span`, up to ten confidence-ordered disjoint candidates
in `.spans`, and top-level `.confidence`. Each candidate has `text`, `start`,
`end`, and `confidence`; `.span` is always `.spans[0]`. For only the
extracted string, use `str = Question(type="span", instructions=...)`.
Dictionary requests support `Datetime(instructions=..., format=...)`,
`Text(instructions=...)`, and `Span(instructions=...)`; each supports `.nullable()`.
Dictionary datetime answers retain the formatted string.


### Unified primitives

Public primitive classes represent both question definitions and answered objects.
Answers expose `Choice.choice`, `Score.score`, `Span.span.text`/`.span.start`/`.span.end`,
`Text.text`, `Number.number`, `Noul.noul`, and `Datetime.datetime`.
Existing `*Answer` classes remain supported for response typing and validation;
answered public objects subclass them.

`questions` accepts a dictionary or a Python `Questions` class. It may still be
omitted for saved models, as before. Individual primitive instances or classes
are not accepted as `questions`.

```python
result = client.predictions.create(
    model="mo-2.1",
    state="The event is in Paris.",
    questions={"evidence": Span(instructions="Find the city name")},
)
span = result.answers["evidence"]
print(span.span.text, span.span.start, span.span.end)
print(span.name, span.instructions)
```

Names are injected from dictionary keys or `Questions` field names. Constructor
`name` is optional metadata; the dictionary key or `Questions` field takes
precedence. Input question objects are not mutated by inference.

`Questions` classes can use `evidence: Span = Question(instructions="Find evidence")`
and access `result.evidence.span.text`. Existing native annotations retain their
value extraction behavior. Existing dictionary response envelopes and explicit
`response_model` validation remain supported.

Answer fields are unavailable before inference. Explicit request serialization
excludes answer fields and local metadata. Reusing an answered object inside a
question dictionary sends its original definition. If that definition is
unavailable (e.g. omitted saved-model questions), instructions are `None`, and
resending it raises `ValueError` instead of guessing a configuration.


### Primitive fields and generic Choice

Prefer primitive annotations when you want the API answer and its confidence or
probabilities. Native annotations remain supported for existing callers.

```python
from typing import Literal
from modaic import Choice, Date, Datetime, Noul, Question, Questions, Time


class Review(Questions):
    country: Choice[Literal["fr", "us"]] | None = Question(
        instructions="Which country?",
        criteria=["France", "United States"],
    )
    relevant: Noul = Question(instructions="Is this relevant?")
    published: Date = Question(instructions="Publication date?")
    opening: Time = Question(instructions="Opening time?")
    event: Datetime = Question(instructions="Event time?")
```

`result.country.choice` is statically `Literal["fr", "us"]` after a null
check. Bare `Choice` defaults to `Choice[str]`. Generic criteria may be omitted
(descriptions default to their keys), supplied as a list in literal order, or
as a dictionary with exactly the literal keys. Unexpected choice values fail
response validation. Use `Choice[Literal[...]]`, not `Choice["fr", "us"]`,
for standard static type checking.

`Date` and `Time` subclass `Datetime`. Their format defaults are `YYYY-MM-DD`,
`HH:MM`, and `YYYY-MM-DDTHH:MM` for `Datetime`. All return `.datetime` strings
plus confidence and probabilities. Explicit format overrides preserve more or
less precision. `Date` supports date-only patterns and `Time` time-only patterns.
Generic Choice and datetime subclasses are preserved in returned dictionary
answers as well as `Questions` fields. Native `date`/`time`/`datetime` annotations
still return native Python objects with the same defaults.


### Image boxes

Use `Box(instructions=...)` inside a question dictionary, or annotate a `Questions`
field as `Box = Question(instructions=...)`. The answer is a `Box` instance with
`.box.top`, `.box.bottom`, `.box.left`, `.box.right`, and `.confidence`.
Coordinates are normalized to [0, 1], with top < bottom and left < right.
`Box` supports nullable composition. `BoxAnswer` is available for response typing.
The wire question remains `{ "type": "box", "instructions": "..." }`.


Answered Python primitives remain mutable, and `model_dump()` / `model_dump_json()`
serialize their current answer fields. Their original question definition is
kept separately for request serialization. `bool(noul)` is true exactly when
`noul.noul > 0.5` (exactly 0.5 is false). This does not change the numeric
probability or the separate nullable answerability threshold. Evaluating an
unanswered Noul question as a boolean raises `AttributeError`.


### Response envelopes and named answers

`Questions` extends `PredictionResponse`. A class-based request retains `answers`,
`model`, `usage`, request/capture metadata, and typed views, and adds statically
typed top-level fields. For primitive annotations,
`result.relevant is result.answers["relevant"]`; both expose `.noul`.
This is the same access pattern provided by a `PredictionResponse` subclass passed
as `response_model`. `Questions` fields also define the request questions, so no
separate response model is needed. Metadata names are reserved for the envelope.
Legacy native annotations still project values at the named field, while the
raw primitive answer remains available in `answers`.


Python Score answers use integer keys for `.legend` and `.probabilities`, matching
TypeSafe's Python SDK. This intentionally changes earlier Modaic string-keyed
maps: use `answer.probabilities[0]`, not `["0"]`. `model_dump()` preserves integer
keys; JSON serialization converts them to strings as required by JSON.
Box confidence may be `None`. Custom response-model `before` validators receive
raw answer dictionaries; unification occurs after response validation. Custom
Answer subclasses and their validation results are preserved.

Compatibility notes: the public `Question` name is now the `Questions` field
factory. Older raw-dictionary annotations using `dict[str, Question]` should use
`dict[str, QuestionLike]`; runtime dictionary requests remain supported.
Explicit response models may return a generated subclass: `isinstance(result,
Review)` remains true, but exact `type(result) is Review` is not guaranteed.
## Mo extraction and boxes

Select `mo-2.1` for new Mo extraction requests. `Span` extracts an exact
substring from a string state; `Box` (`type: "box"`) localizes an image region.
Both require nonempty string instructions and reject criteria.
Span answers expose `.span.text`, `.span.start`, `.span.end`, and `.confidence`; offsets count
UTF-16 code units and end is exclusive. Box answers contain
`box: {top, bottom, left, right}` normalized to [0, 1], and confidence.
Pass inline `assets` to `predictions.create`, mapping an asset ID to an `ImageAsset` (`{"type": "image", "format": "png" | "jpg" | "jpeg", "data_base64": "..."}`), `AudioAsset` (`{"type": "audio", "format": "wav" | "mp3", "data_base64": "..."}`), or `VideoAsset` (`{"type": "video", "format": "mp4" | "webm", "data_base64": "..."}`). Reference IDs in `state`, `instructions`, or supported `criteria`; no separate upload is required. Audio and video assets are supported on `cloudflare/clef-omni`.
`mo-latest` resolves to `mo-2.1`.
Run a JSON inference request (including inline assets) with
`modaic --json predictions create --request request.json`.

The CLI accepts these question shapes in `modaic models create WORKSPACE SLUG --config model.json` and `modaic models update WORKSPACE/MODEL --config model.json`. Put the base model and questions in the configuration; supply image assets on inference requests.

Span answers contain a nested value: `.span.text`, `.span.start`, and `.span.end`.
The API and SDK use the same `type: "span"` contract.

Span `.probabilities` is a dictionary keyed by string IDs. Currently it contains
only `"0"`, with `text`, `start`, `end`, and `probability` equal to the answer
confidence. Python entries expose attributes; TypeScript entries expose properties.

### Number answers

Number answers expose `.number`, `.confidence`, `.variance`, and optional
`.probabilities`, matching the API. Datetime answers likewise expose optional
`.probabilities`. The field is `None` unless experimental sampling was requested.
Confidence is separate from the sampled alternatives distribution and variance.

`result.numbers`, `result.texts`, and `result.datetimes` filter `result.answers`
by primitive type. They contain the same answer objects; `Questions` fields and
explicit response-model fields remain available as before. Native `int` and
`float` `Questions` fields extract the `.number` value.

Raw request typing is available through `NumberQuestion`, `NumberCriteria`,
`TextQuestion`, `DatetimeQuestion`, `DatetimeCriteria`, and `SpanQuestion`.


## Permanent dataset deletion

Delete by workspace and dataset name. A queued, running, or paused job using the
dataset causes HTTP 409 (`dataset_in_use`). Accepted requests return 202 with
`id`, `name`, `status`, `createdAt`, and `completedAt`. Poll until `completed`;
`failed` means cleanup needs a retry through the delete method. New API reads are
revoked immediately; physical cleanup drains outstanding upload grants first.

```python
deletion = client.datasets.delete("acme", "train")
result = client.datasets.wait_for_deletion("acme", deletion.id)
```

The async client exposes the same methods with `await`. `get_deletion` reads
progress. Optional wait arguments are `poll_interval` and `timeout` in seconds.

Fine-tuning supports pause/resume and saved optimizer checkpoints. Use `client.fine_tunes.pause(job_id)`, `resume(job_id)`, `list_checkpoints(job_id)`, and `delete_checkpoint(job_id, checkpoint_id)`. Pause saves a fresh checkpoint before releasing compute. Deleting a paused resume checkpoint prevents resuming. Active jobs must be paused or finished before individual checkpoint deletion.

## Continue training from a completed fine-tune

To train on new data after a successful Mo 2.1 LoRA run, select its published
revision in `model` (for example, `acme/support-priority@v1`) and select LoRA.
The new job loads the saved adapter and classification head, uses the saved
question instructions, and starts a fresh optimizer at step zero.

```python
job = client.fine_tunes.create(
    model="acme/support-priority@v1",
    training_file="expanded-labels",
    training_type="lora",
)
```

To continue optimizer progress, pass `from_checkpoint` with a completed job UUID
or model path, optionally followed by `:step`. Omitting the step selects
the latest retained checkpoint. Use the same workspace, base model, training
mode, datasets (including validation and evaluation), and compatible optimizer
settings. Increase total epochs to train further. An explicit `model@revision`
and `from_checkpoint` cannot be combined.

## Dedicated deployments and WebSocket streaming

`client.deployments` (available on both `Modaic` and `AsyncModaic`) manages dedicated GPU deployments for any supported base model or custom repository:
- Lifecycle: `options()`, `create(workspace=..., model=..., region=..., wait=False)`, `list(workspace=...)`, `get(deployment_id)`, `update(deployment_id, ...)`, `wait(deployment_id)`, `pause(deployment_id)` *(scales to 0)*, `resume(deployment_id)`, `delete(deployment_id)` *(permanently removes)*, and `events(deployment_id)`.
- WebSocket streaming (`systemone-ws-v1`, supported across all dedicated models): `client.deployments.stream(deployment_id, drop_policy="fifo" | "latest", questions=...)` connects to `wss://<dedicated-host>/v1/systemone/stream` with `Authorization: Bearer <api_key>`, awaits `{"type": "ready", ...}`, and automatically packs raw-bytes `StreamAsset(data=..., format=...)` entries into zero-base64 binary `"part"` frames.
- Every sent frame uses the envelope `{"id": "...", "drop_policy": "...", "request": <SystemOneRequest>}` and receives one typed server event (`StreamResponseEvent`, `StreamDroppedEvent`, or `StreamErrorEvent`).

```python
from modaic import Modaic, Choice, StreamAsset

with Modaic() as client:
    dep = client.deployments.create(
        workspace="acme", model="mo-latest", region="us-east", wait=True
    )
    try:
        with client.deployments.stream(dep.id, drop_policy="latest") as stream:
            res = stream.decide(
                state="Frame: @frame",
                assets={"@frame": StreamAsset(data=jpeg_bytes, format="jpeg")},
                questions={"clear": Choice(criteria={"yes": "Clear", "no": "Blocked"})},
            )
    finally:
        client.deployments.pause(dep.id)  # or client.deployments.delete(dep.id)
```
