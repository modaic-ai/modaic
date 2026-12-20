from __future__ import annotations

import asyncio
import json
import struct
import time
from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast
from urllib.parse import quote
from uuid import uuid4

from pydantic import BaseModel, ValidationError
from websockets.asyncio.client import ClientConnection as AsyncWSConnection
from websockets.asyncio.client import connect as async_ws_connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, WebSocketException
from websockets.sync.client import ClientConnection as SyncWSConnection
from websockets.sync.client import connect as sync_ws_connect

from ._questions import Questions, prepare
from ._resources import UNSET, _questions_payload, _Unset
from ._transport import AsyncTransport, SyncTransport
from .errors import ModaicConnectionError, ModaicError, ModaicTimeoutError
from .types import (
    APIModel,
    DecisionResponse,
    Deployment,
    DeploymentEventList,
    DeploymentList,
    DeploymentOptions,
    InlineAsset,
    JsonValue,
    QuestionLike,
    ReasoningEffort,
)

StreamDropPolicy = Literal["fifo", "latest"]
StreamQuestions = Mapping[str, QuestionLike | Mapping[str, Any]] | type[Questions] | _Unset
_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "deleted"})


class _DeploymentEnvelope(APIModel):
    deployment: Deployment


@dataclass(frozen=True, slots=True)
class StreamAsset:
    """Raw binary media asset transmitted as a zero-base64 WebSocket frame part."""

    data: bytes | bytearray | memoryview
    format: str
    type: Literal["image", "audio", "video"] = "image"
    cache: bool = False


class StreamReadyEvent(APIModel):
    type: Literal["ready"] = "ready"
    protocol: str
    session_cache_enabled: bool
    max_hot_assets: int
    max_ram_bytes: int


class StreamResponseEvent(APIModel):
    type: Literal["response"] = "response"
    id: str
    response: Any


class StreamDroppedEvent(APIModel):
    type: Literal["dropped"] = "dropped"
    id: str
    superseded_by: str


class StreamErrorDetail(APIModel):
    type: str
    message: str
    missing: list[str] | None = None


class StreamErrorEvent(APIModel):
    type: Literal["error"] = "error"
    id: str | None = None
    error: StreamErrorDetail


StreamEvent = StreamReadyEvent | StreamResponseEvent | StreamDroppedEvent | StreamErrorEvent


def _segment(value: str) -> str:
    return quote(value, safe="")


def derive_stream_url(endpoint_url: str) -> str:
    """Convert a deployment HTTP(S) endpoint URL to its WebSocket ``/stream`` URL."""
    stripped = endpoint_url.strip().rstrip("/")
    if stripped.startswith("https://"):
        ws_url = "wss://" + stripped[len("https://") :]
    elif stripped.startswith("http://"):
        ws_url = "ws://" + stripped[len("http://") :]
    elif stripped.startswith(("wss://", "ws://")):
        ws_url = stripped
    else:
        raise ValueError(f"Unsupported deployment endpoint URL scheme: {endpoint_url!r}")
    if not ws_url.endswith("/stream"):
        ws_url = f"{ws_url}/stream"
    return ws_url


def pack_stream_frame(
    header: Mapping[str, Any], parts: Sequence[bytes | bytearray | memoryview]
) -> bytes:
    """Encode a binary WebSocket frame: 4-byte big-endian header length + JSON + raw parts."""
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return b"".join(
        [struct.pack(">I", len(header_bytes)), header_bytes, *(bytes(part) for part in parts)]
    )


def unpack_stream_frame(
    frame: bytes | bytearray | memoryview,
) -> tuple[dict[str, Any], list[bytes]]:
    """Decode a binary WebSocket frame into its JSON header and ordered raw part payloads."""
    buf = memoryview(frame)
    if len(buf) < 4:
        raise ValueError("Binary stream frame is too short to contain a header length.")
    header_len = struct.unpack(">I", buf[:4])[0]
    if len(buf) < 4 + header_len:
        raise ValueError("Binary stream frame is truncated before the end of its JSON header.")
    header = json.loads(bytes(buf[4 : 4 + header_len]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Binary stream frame header must be a JSON object.")

    part_specs: list[tuple[int, int]] = []
    request = header.get("request")
    if isinstance(request, Mapping):
        assets = request.get("assets")
        if isinstance(assets, Mapping):
            for entry in assets.values():
                if isinstance(entry, Mapping) and "part" in entry:
                    part_idx = entry["part"]
                    part_size = entry.get("bytes")
                    if not isinstance(part_idx, int) or not isinstance(part_size, int):
                        raise ValueError(
                            "Binary asset part descriptor must specify integer part and bytes."
                        )
                    part_specs.append((part_idx, part_size))

    part_specs.sort(key=lambda item: item[0])
    parts: list[bytes] = []
    offset = 4 + header_len
    for expected_idx, (part_idx, part_size) in enumerate(part_specs):
        if part_idx != expected_idx:
            raise ValueError(
                f"Binary asset parts must be contiguous starting at 0; got {part_idx}."
            )
        if part_size < 0 or offset + part_size > len(buf):
            raise ValueError(f"Binary stream frame is truncated at part {part_idx}.")
        parts.append(bytes(buf[offset : offset + part_size]))
        offset += part_size

    if offset != len(buf):
        raise ValueError("Binary stream frame has trailing bytes beyond declared parts.")
    return header, parts


def _create_body(
    *,
    workspace: str,
    model: str,
    name: str | None,
    revision: str | None,
    region: str | None,
    regions: Sequence[str] | None,
    gpu: str | None,
    scale_to_zero: bool | None,
    min_replicas: int | None,
    max_replicas: int | None,
    buffer_containers: int | None,
    target_concurrency: int | None,
    max_concurrency: int | None,
    scaledown_window_seconds: int | None,
    overflow_policy: str | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"workspace": workspace, "model": model}
    for key, value in (
        ("name", name),
        ("revision", revision),
        ("region", region),
        ("regions", list(regions) if regions is not None else None),
        ("gpu", gpu),
        ("scaleToZero", scale_to_zero),
        ("minReplicas", min_replicas),
        ("maxReplicas", max_replicas),
        ("bufferContainers", buffer_containers),
        ("targetConcurrency", target_concurrency),
        ("maxConcurrency", max_concurrency),
        ("scaledownWindowSeconds", scaledown_window_seconds),
        ("overflowPolicy", overflow_policy),
    ):
        if value is not None:
            body[key] = value
    return body


def _update_body(
    *,
    name: str | None,
    revision: str | None,
    regions: Sequence[str] | None,
    scale_to_zero: bool | None,
    min_replicas: int | None,
    max_replicas: int | None,
    buffer_containers: int | None,
    target_concurrency: int | None,
    max_concurrency: int | None,
    scaledown_window_seconds: int | None,
    overflow_policy: str | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for key, value in (
        ("name", name),
        ("revision", revision),
        ("regions", list(regions) if regions is not None else None),
        ("scaleToZero", scale_to_zero),
        ("minReplicas", min_replicas),
        ("maxReplicas", max_replicas),
        ("bufferContainers", buffer_containers),
        ("targetConcurrency", target_concurrency),
        ("maxConcurrency", max_concurrency),
        ("scaledownWindowSeconds", scaledown_window_seconds),
        ("overflowPolicy", overflow_policy),
    ):
        if value is not None:
            body[key] = value
    return body


def _list_params(
    *,
    workspace: str | None,
    status: str | None,
    model: str | None,
    include_deleted: bool | None,
    limit: int | None,
    offset: int | None,
) -> dict[str, Any] | None:
    params: dict[str, Any] = {}
    if workspace is not None:
        params["workspace"] = workspace
    if status is not None:
        params["status"] = status
    if model is not None:
        params["model"] = model
    if include_deleted is not None:
        params["includeDeleted"] = str(include_deleted).lower()
    if limit is not None:
        params["limit"] = limit
    if offset is not None:
        params["offset"] = offset
    return params or None


def _resolve_endpoint_url(deployment: Deployment) -> str:
    url = deployment.direct_endpoint_url or deployment.endpoint_url
    if not url:
        raise ValueError(
            f"Deployment {deployment.id} has no endpoint URL yet (status={deployment.status!r})."
        )
    return derive_stream_url(url)


def _encode_assets(
    assets: Mapping[str, StreamAsset | InlineAsset | JsonValue],
) -> tuple[dict[str, Any], list[bytes]]:
    encoded: dict[str, Any] = {}
    parts: list[bytes] = []
    for name, asset in assets.items():
        if isinstance(asset, StreamAsset):
            raw = bytes(asset.data)
            part_idx = len(parts)
            parts.append(raw)
            entry: dict[str, Any] = {
                "type": asset.type,
                "format": asset.format,
                "part": part_idx,
                "bytes": len(raw),
            }
            if asset.cache:
                entry["cache"] = True
            encoded[name] = entry
        elif isinstance(asset, Mapping):
            asset_map = cast(Mapping[str, Any], asset)
            raw_data = asset_map.get("data")
            if isinstance(raw_data, (bytes, bytearray, memoryview)):
                raw = bytes(raw_data)
                part_idx = len(parts)
                parts.append(raw)
                entry = {k: v for k, v in asset_map.items() if k != "data"}
                entry.setdefault("type", "image")
                entry["part"] = part_idx
                entry["bytes"] = len(raw)
                encoded[name] = entry
            else:
                encoded[name] = asset
        else:
            encoded[name] = asset
    return encoded, parts


def _build_stream_payload(
    *,
    request_id: str,
    drop_policy: StreamDropPolicy,
    state: JsonValue,
    questions: Mapping[str, QuestionLike | Mapping[str, Any]] | type[Questions] | _Unset,
    assets: Mapping[str, StreamAsset | InlineAsset | JsonValue] | _Unset,
    model: str | None,
    revision: str | _Unset,
    example_id: str | _Unset,
    capture: bool | _Unset,
    reasoning_effort: ReasoningEffort | _Unset,
    evict_assets: Sequence[str] | None,
    response_model: type[BaseModel],
) -> tuple[str | bytes, type[BaseModel]]:
    if (
        not isinstance(questions, _Unset)
        and not isinstance(questions, Mapping)
        and not (isinstance(questions, type) and issubclass(questions, Questions))
    ):
        raise TypeError("questions must be a dictionary or Questions class")
    prepared_questions, resolved_model = prepare(questions, response_model)
    if (
        not isinstance(resolved_model, type)
        or not issubclass(resolved_model, BaseModel)
        or resolved_model is BaseModel
    ):
        raise TypeError("response_model must be a pydantic BaseModel subclass")

    request_body: dict[str, Any] = {"state": state}
    if model is not None:
        request_body["model"] = model
    if not isinstance(prepared_questions, _Unset):
        request_body["questions"] = _questions_payload(prepared_questions)
    if not isinstance(revision, _Unset):
        request_body["revision"] = revision
    if not isinstance(example_id, _Unset):
        request_body["example_id"] = example_id
    if not isinstance(capture, _Unset):
        request_body["capture"] = capture
    if not isinstance(reasoning_effort, _Unset):
        request_body["reasoning_effort"] = reasoning_effort

    binary_parts: list[bytes] = []
    if not isinstance(assets, _Unset):
        encoded_assets, binary_parts = _encode_assets(assets)
        request_body["assets"] = encoded_assets

    envelope: dict[str, Any] = {
        "id": request_id,
        "drop_policy": drop_policy,
        "request": request_body,
    }
    if evict_assets is not None:
        envelope["evict_assets"] = list(evict_assets)

    if binary_parts:
        return pack_stream_frame(envelope, binary_parts), resolved_model
    return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False), resolved_model


def _parse_server_frame(
    raw: str | bytes,
    pending_models: dict[str, type[BaseModel]],
) -> StreamEvent:
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModaicConnectionError("Deployment stream returned invalid JSON.") from exc

    if not isinstance(data, Mapping) or not isinstance(data.get("type"), str):
        raise ModaicConnectionError("Deployment stream returned a malformed frame.")

    frame_type = data["type"]
    try:
        if frame_type == "ready":
            return StreamReadyEvent.model_validate(data)
        if frame_type == "response":
            req_id = data.get("id")
            if not isinstance(req_id, str):
                raise ModaicConnectionError("Deployment stream response frame missing string id.")
            model_cls = pending_models.pop(req_id, DecisionResponse)
            parsed_response = model_cls.model_validate(data.get("response"))
            return StreamResponseEvent(id=req_id, response=parsed_response)
        if frame_type == "dropped":
            event = StreamDroppedEvent.model_validate(data)
            pending_models.pop(event.id, None)
            return event
        if frame_type == "error":
            err_event = StreamErrorEvent.model_validate(data)
            if err_event.id is not None:
                pending_models.pop(err_event.id, None)
            return err_event
    except ValidationError as exc:
        raise ModaicConnectionError(
            f"Deployment stream returned an unexpected {frame_type!r} frame."
        ) from exc

    raise ModaicConnectionError(f"Deployment stream returned unknown frame type {frame_type!r}.")


class DeploymentStream:
    """Synchronous WebSocket stream connected to a dedicated deployment."""

    def __init__(
        self,
        *,
        deployments: Deployments,
        deployment: str | Deployment,
        api_key: str,
        drop_policy: StreamDropPolicy = "fifo",
        questions: StreamQuestions = UNSET,
        stream_url: str | None = None,
    ) -> None:
        self._deployments = deployments
        self._deployment = deployment
        self._api_key = api_key
        self._drop_policy: StreamDropPolicy = drop_policy
        self._default_questions = questions
        self._stream_url = derive_stream_url(stream_url) if stream_url is not None else None
        self._ws: SyncWSConnection | None = None
        self._ready: StreamReadyEvent | None = None
        self._pending_models: dict[str, type[BaseModel]] = {}

    @property
    def ready(self) -> StreamReadyEvent:
        if self._ready is None:
            raise RuntimeError("DeploymentStream is not connected; use it as a context manager.")
        return self._ready

    def _resolve_url(self) -> str:
        if self._stream_url is not None:
            return self._stream_url
        if isinstance(self._deployment, Deployment):
            self._stream_url = _resolve_endpoint_url(self._deployment)
        else:
            fetched = self._deployments.get(self._deployment)
            self._stream_url = _resolve_endpoint_url(fetched)
        return self._stream_url

    def connect(self) -> DeploymentStream:
        if self._ws is not None:
            return self
        url = self._resolve_url()
        try:
            ws = sync_ws_connect(
                url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except (OSError, WebSocketException) as exc:
            raise ModaicConnectionError(
                f"Could not connect to deployment stream at {url}."
            ) from exc
        self._ws = ws
        try:
            first = self.recv()
        except Exception:
            self.close()
            raise
        if not isinstance(first, StreamReadyEvent):
            self.close()
            if isinstance(first, StreamErrorEvent):
                raise ModaicError(
                    f"Deployment stream handshake failed ({first.error.type}): "
                    f"{first.error.message}"
                )
            raise ModaicConnectionError(
                f"Expected initial 'ready' frame from deployment stream, got {first.type!r}."
            )
        self._ready = first
        return self

    def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            ws.close()

    def __enter__(self) -> DeploymentStream:
        return self.connect()

    def __exit__(self, *_: object) -> None:
        self.close()

    def _require_ws(self) -> SyncWSConnection:
        if self._ws is None:
            raise RuntimeError("DeploymentStream is not connected.")
        return self._ws

    def send(
        self,
        *,
        state: JsonValue,
        questions: StreamQuestions = UNSET,
        assets: Mapping[str, StreamAsset | InlineAsset | JsonValue] | _Unset = UNSET,
        model: str | None = None,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        drop_policy: StreamDropPolicy | None = None,
        request_id: str | None = None,
        evict_assets: Sequence[str] | None = None,
        response_model: type[BaseModel] = DecisionResponse,
    ) -> str:
        ws = self._require_ws()
        effective_questions = (
            self._default_questions if isinstance(questions, _Unset) else questions
        )
        req_id = request_id or uuid4().hex
        frame, resolved_model = _build_stream_payload(
            request_id=req_id,
            drop_policy=drop_policy or self._drop_policy,
            state=state,
            questions=effective_questions,
            assets=assets,
            model=model,
            revision=revision,
            example_id=example_id,
            capture=capture,
            reasoning_effort=reasoning_effort,
            evict_assets=evict_assets,
            response_model=response_model,
        )
        self._pending_models[req_id] = resolved_model
        try:
            ws.send(frame)
        except (OSError, WebSocketException) as exc:
            self._pending_models.pop(req_id, None)
            raise ModaicConnectionError("Failed to send frame on deployment stream.") from exc
        return req_id

    def recv(self) -> StreamEvent:
        ws = self._require_ws()
        try:
            raw = ws.recv()
        except ConnectionClosed as exc:
            raise ModaicConnectionError("Deployment stream closed.") from exc
        except (OSError, WebSocketException) as exc:
            raise ModaicConnectionError("Failed to read frame from deployment stream.") from exc
        return _parse_server_frame(raw, self._pending_models)

    def __iter__(self) -> Iterator[StreamEvent]:
        ws = self._require_ws()
        while True:
            try:
                raw = ws.recv()
            except ConnectionClosedOK:
                return
            except ConnectionClosed as exc:
                raise ModaicConnectionError("Deployment stream closed unexpectedly.") from exc
            except (OSError, WebSocketException) as exc:
                raise ModaicConnectionError("Failed to read frame from deployment stream.") from exc
            yield _parse_server_frame(raw, self._pending_models)

    def decide(
        self,
        *,
        state: JsonValue,
        questions: StreamQuestions = UNSET,
        assets: Mapping[str, StreamAsset | InlineAsset | JsonValue] | _Unset = UNSET,
        model: str | None = None,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        drop_policy: StreamDropPolicy | None = None,
        request_id: str | None = None,
        evict_assets: Sequence[str] | None = None,
        response_model: type[BaseModel] = DecisionResponse,
    ) -> Any:
        req_id = self.send(
            state=state,
            questions=questions,
            assets=assets,
            model=model,
            revision=revision,
            example_id=example_id,
            capture=capture,
            reasoning_effort=reasoning_effort,
            drop_policy=drop_policy,
            request_id=request_id,
            evict_assets=evict_assets,
            response_model=response_model,
        )
        while True:
            event = self.recv()
            if isinstance(event, StreamResponseEvent) and event.id == req_id:
                return event.response
            if isinstance(event, StreamErrorEvent) and (event.id == req_id or event.id is None):
                raise ModaicError(
                    f"Deployment stream error ({event.error.type}): {event.error.message}"
                )
            if isinstance(event, StreamDroppedEvent) and event.id == req_id:
                raise ModaicError(
                    f"Deployment stream request {req_id} was dropped "
                    f"(superseded by {event.superseded_by})."
                )


class AsyncDeploymentStream:
    """Asynchronous WebSocket stream connected to a dedicated deployment."""

    def __init__(
        self,
        *,
        deployments: AsyncDeployments,
        deployment: str | Deployment,
        api_key: str,
        drop_policy: StreamDropPolicy = "fifo",
        questions: StreamQuestions = UNSET,
        stream_url: str | None = None,
    ) -> None:
        self._deployments = deployments
        self._deployment = deployment
        self._api_key = api_key
        self._drop_policy: StreamDropPolicy = drop_policy
        self._default_questions = questions
        self._stream_url = derive_stream_url(stream_url) if stream_url is not None else None
        self._ws: AsyncWSConnection | None = None
        self._ready: StreamReadyEvent | None = None
        self._pending_models: dict[str, type[BaseModel]] = {}

    @property
    def ready(self) -> StreamReadyEvent:
        if self._ready is None:
            raise RuntimeError(
                "AsyncDeploymentStream is not connected; use it as an async context manager."
            )
        return self._ready

    async def _resolve_url(self) -> str:
        if self._stream_url is not None:
            return self._stream_url
        if isinstance(self._deployment, Deployment):
            self._stream_url = _resolve_endpoint_url(self._deployment)
        else:
            fetched = await self._deployments.get(self._deployment)
            self._stream_url = _resolve_endpoint_url(fetched)
        return self._stream_url

    async def connect(self) -> AsyncDeploymentStream:
        if self._ws is not None:
            return self
        url = await self._resolve_url()
        try:
            ws = await async_ws_connect(
                url,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
            )
        except (OSError, WebSocketException) as exc:
            raise ModaicConnectionError(
                f"Could not connect to deployment stream at {url}."
            ) from exc
        self._ws = ws
        try:
            first = await self.recv()
        except Exception:
            await self.close()
            raise
        if not isinstance(first, StreamReadyEvent):
            await self.close()
            if isinstance(first, StreamErrorEvent):
                raise ModaicError(
                    f"Deployment stream handshake failed ({first.error.type}): "
                    f"{first.error.message}"
                )
            raise ModaicConnectionError(
                f"Expected initial 'ready' frame from deployment stream, got {first.type!r}."
            )
        self._ready = first
        return self

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            await ws.close()

    async def __aenter__(self) -> AsyncDeploymentStream:
        return await self.connect()

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _require_ws(self) -> AsyncWSConnection:
        if self._ws is None:
            raise RuntimeError("AsyncDeploymentStream is not connected.")
        return self._ws

    async def send(
        self,
        *,
        state: JsonValue,
        questions: StreamQuestions = UNSET,
        assets: Mapping[str, StreamAsset | InlineAsset | JsonValue] | _Unset = UNSET,
        model: str | None = None,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        drop_policy: StreamDropPolicy | None = None,
        request_id: str | None = None,
        evict_assets: Sequence[str] | None = None,
        response_model: type[BaseModel] = DecisionResponse,
    ) -> str:
        ws = self._require_ws()
        effective_questions = (
            self._default_questions if isinstance(questions, _Unset) else questions
        )
        req_id = request_id or uuid4().hex
        frame, resolved_model = _build_stream_payload(
            request_id=req_id,
            drop_policy=drop_policy or self._drop_policy,
            state=state,
            questions=effective_questions,
            assets=assets,
            model=model,
            revision=revision,
            example_id=example_id,
            capture=capture,
            reasoning_effort=reasoning_effort,
            evict_assets=evict_assets,
            response_model=response_model,
        )
        self._pending_models[req_id] = resolved_model
        try:
            await ws.send(frame)
        except (OSError, WebSocketException) as exc:
            self._pending_models.pop(req_id, None)
            raise ModaicConnectionError("Failed to send frame on deployment stream.") from exc
        return req_id

    async def recv(self) -> StreamEvent:
        ws = self._require_ws()
        try:
            raw = await ws.recv()
        except ConnectionClosed as exc:
            raise ModaicConnectionError("Deployment stream closed.") from exc
        except (OSError, WebSocketException) as exc:
            raise ModaicConnectionError("Failed to read frame from deployment stream.") from exc
        return _parse_server_frame(raw, self._pending_models)

    def __aiter__(self) -> AsyncIterator[StreamEvent]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[StreamEvent]:
        ws = self._require_ws()
        while True:
            try:
                raw = await ws.recv()
            except ConnectionClosedOK:
                return
            except ConnectionClosed as exc:
                raise ModaicConnectionError("Deployment stream closed unexpectedly.") from exc
            except (OSError, WebSocketException) as exc:
                raise ModaicConnectionError("Failed to read frame from deployment stream.") from exc
            yield _parse_server_frame(raw, self._pending_models)

    async def decide(
        self,
        *,
        state: JsonValue,
        questions: StreamQuestions = UNSET,
        assets: Mapping[str, StreamAsset | InlineAsset | JsonValue] | _Unset = UNSET,
        model: str | None = None,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        drop_policy: StreamDropPolicy | None = None,
        request_id: str | None = None,
        evict_assets: Sequence[str] | None = None,
        response_model: type[BaseModel] = DecisionResponse,
    ) -> Any:
        req_id = await self.send(
            state=state,
            questions=questions,
            assets=assets,
            model=model,
            revision=revision,
            example_id=example_id,
            capture=capture,
            reasoning_effort=reasoning_effort,
            drop_policy=drop_policy,
            request_id=request_id,
            evict_assets=evict_assets,
            response_model=response_model,
        )
        while True:
            event = await self.recv()
            if isinstance(event, StreamResponseEvent) and event.id == req_id:
                return event.response
            if isinstance(event, StreamErrorEvent) and (event.id == req_id or event.id is None):
                raise ModaicError(
                    f"Deployment stream error ({event.error.type}): {event.error.message}"
                )
            if isinstance(event, StreamDroppedEvent) and event.id == req_id:
                raise ModaicError(
                    f"Deployment stream request {req_id} was dropped "
                    f"(superseded by {event.superseded_by})."
                )


class Deployments:
    """Synchronous dedicated deployments resource."""

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def options(self) -> DeploymentOptions:
        return cast(
            DeploymentOptions,
            self._transport.request("GET", "/deployments/options", model=DeploymentOptions),
        )

    def create(
        self,
        *,
        workspace: str,
        model: str,
        name: str | None = None,
        revision: str | None = None,
        region: str | None = None,
        regions: Sequence[str] | None = None,
        gpu: str | None = None,
        scale_to_zero: bool | None = None,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
        buffer_containers: int | None = None,
        target_concurrency: int | None = None,
        max_concurrency: int | None = None,
        scaledown_window_seconds: int | None = None,
        overflow_policy: str | None = None,
        idempotency_key: str | None = None,
        wait: bool = False,
        wait_timeout: float = 600.0,
        poll_interval: float = 2.0,
    ) -> Deployment:
        envelope = cast(
            _DeploymentEnvelope,
            self._transport.request(
                "POST",
                "/deployments",
                json=_create_body(
                    workspace=workspace,
                    model=model,
                    name=name,
                    revision=revision,
                    region=region,
                    regions=regions,
                    gpu=gpu,
                    scale_to_zero=scale_to_zero,
                    min_replicas=min_replicas,
                    max_replicas=max_replicas,
                    buffer_containers=buffer_containers,
                    target_concurrency=target_concurrency,
                    max_concurrency=max_concurrency,
                    scaledown_window_seconds=scaledown_window_seconds,
                    overflow_policy=overflow_policy,
                ),
                headers={"idempotency-key": idempotency_key} if idempotency_key else None,
                model=_DeploymentEnvelope,
            ),
        )
        deployment = envelope.deployment
        if wait:
            return self.wait(
                deployment.id,
                timeout=wait_timeout,
                poll_interval=poll_interval,
            )
        return deployment

    def list(
        self,
        *,
        workspace: str | None = None,
        status: str | None = None,
        model: str | None = None,
        include_deleted: bool | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> DeploymentList:
        return cast(
            DeploymentList,
            self._transport.request(
                "GET",
                "/deployments",
                params=_list_params(
                    workspace=workspace,
                    status=status,
                    model=model,
                    include_deleted=include_deleted,
                    limit=limit,
                    offset=offset,
                ),
                model=DeploymentList,
            ),
        )

    def get(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            self._transport.request(
                "GET", f"/deployments/{_segment(deployment_id)}", model=Deployment
            ),
        )

    def update(
        self,
        deployment_id: str,
        *,
        name: str | None = None,
        revision: str | None = None,
        regions: Sequence[str] | None = None,
        scale_to_zero: bool | None = None,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
        buffer_containers: int | None = None,
        target_concurrency: int | None = None,
        max_concurrency: int | None = None,
        scaledown_window_seconds: int | None = None,
        overflow_policy: str | None = None,
    ) -> Deployment:
        return cast(
            Deployment,
            self._transport.request(
                "PATCH",
                f"/deployments/{_segment(deployment_id)}",
                json=_update_body(
                    name=name,
                    revision=revision,
                    regions=regions,
                    scale_to_zero=scale_to_zero,
                    min_replicas=min_replicas,
                    max_replicas=max_replicas,
                    buffer_containers=buffer_containers,
                    target_concurrency=target_concurrency,
                    max_concurrency=max_concurrency,
                    scaledown_window_seconds=scaledown_window_seconds,
                    overflow_policy=overflow_policy,
                ),
                model=Deployment,
            ),
        )

    def pause(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            self._transport.request(
                "POST", f"/deployments/{_segment(deployment_id)}/pause", model=Deployment
            ),
        )

    def resume(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            self._transport.request(
                "POST", f"/deployments/{_segment(deployment_id)}/resume", model=Deployment
            ),
        )

    def delete(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            self._transport.request(
                "DELETE", f"/deployments/{_segment(deployment_id)}", model=Deployment
            ),
        )

    def events(self, deployment_id: str, *, limit: int | None = None) -> DeploymentEventList:
        return cast(
            DeploymentEventList,
            self._transport.request(
                "GET",
                f"/deployments/{_segment(deployment_id)}/events",
                params={"limit": limit} if limit is not None else None,
                model=DeploymentEventList,
            ),
        )

    def wait(
        self,
        deployment_id: str,
        *,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
        target_statuses: Collection[str] = ("ready",),
    ) -> Deployment:
        targets = frozenset(target_statuses)
        deadline = time.monotonic() + timeout
        while True:
            deployment = self.get(deployment_id)
            if deployment.status in targets:
                return deployment
            if deployment.status in _TERMINAL_FAILURE_STATUSES:
                detail = deployment.status_message or "no details"
                raise ModaicError(
                    f"Deployment {deployment_id} entered terminal status "
                    f"{deployment.status!r}: {detail}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModaicTimeoutError(f"Timed out waiting for deployment {deployment_id}.")
            time.sleep(min(poll_interval, remaining))

    def stream(
        self,
        deployment: str | Deployment,
        *,
        drop_policy: StreamDropPolicy = "fifo",
        questions: StreamQuestions = UNSET,
        stream_url: str | None = None,
    ) -> DeploymentStream:
        return DeploymentStream(
            deployments=self,
            deployment=deployment,
            api_key=self._transport._api_key,
            drop_policy=drop_policy,
            questions=questions,
            stream_url=stream_url,
        )


class AsyncDeployments:
    """Asynchronous dedicated deployments resource."""

    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def options(self) -> DeploymentOptions:
        return cast(
            DeploymentOptions,
            await self._transport.request("GET", "/deployments/options", model=DeploymentOptions),
        )

    async def create(
        self,
        *,
        workspace: str,
        model: str,
        name: str | None = None,
        revision: str | None = None,
        region: str | None = None,
        regions: Sequence[str] | None = None,
        gpu: str | None = None,
        scale_to_zero: bool | None = None,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
        buffer_containers: int | None = None,
        target_concurrency: int | None = None,
        max_concurrency: int | None = None,
        scaledown_window_seconds: int | None = None,
        overflow_policy: str | None = None,
        idempotency_key: str | None = None,
        wait: bool = False,
        wait_timeout: float = 600.0,
        poll_interval: float = 2.0,
    ) -> Deployment:
        envelope = cast(
            _DeploymentEnvelope,
            await self._transport.request(
                "POST",
                "/deployments",
                json=_create_body(
                    workspace=workspace,
                    model=model,
                    name=name,
                    revision=revision,
                    region=region,
                    regions=regions,
                    gpu=gpu,
                    scale_to_zero=scale_to_zero,
                    min_replicas=min_replicas,
                    max_replicas=max_replicas,
                    buffer_containers=buffer_containers,
                    target_concurrency=target_concurrency,
                    max_concurrency=max_concurrency,
                    scaledown_window_seconds=scaledown_window_seconds,
                    overflow_policy=overflow_policy,
                ),
                headers={"idempotency-key": idempotency_key} if idempotency_key else None,
                model=_DeploymentEnvelope,
            ),
        )
        deployment = envelope.deployment
        if wait:
            return await self.wait(
                deployment.id,
                timeout=wait_timeout,
                poll_interval=poll_interval,
            )
        return deployment

    async def list(
        self,
        *,
        workspace: str | None = None,
        status: str | None = None,
        model: str | None = None,
        include_deleted: bool | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> DeploymentList:
        return cast(
            DeploymentList,
            await self._transport.request(
                "GET",
                "/deployments",
                params=_list_params(
                    workspace=workspace,
                    status=status,
                    model=model,
                    include_deleted=include_deleted,
                    limit=limit,
                    offset=offset,
                ),
                model=DeploymentList,
            ),
        )

    async def get(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            await self._transport.request(
                "GET", f"/deployments/{_segment(deployment_id)}", model=Deployment
            ),
        )

    async def update(
        self,
        deployment_id: str,
        *,
        name: str | None = None,
        revision: str | None = None,
        regions: Sequence[str] | None = None,
        scale_to_zero: bool | None = None,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
        buffer_containers: int | None = None,
        target_concurrency: int | None = None,
        max_concurrency: int | None = None,
        scaledown_window_seconds: int | None = None,
        overflow_policy: str | None = None,
    ) -> Deployment:
        return cast(
            Deployment,
            await self._transport.request(
                "PATCH",
                f"/deployments/{_segment(deployment_id)}",
                json=_update_body(
                    name=name,
                    revision=revision,
                    regions=regions,
                    scale_to_zero=scale_to_zero,
                    min_replicas=min_replicas,
                    max_replicas=max_replicas,
                    buffer_containers=buffer_containers,
                    target_concurrency=target_concurrency,
                    max_concurrency=max_concurrency,
                    scaledown_window_seconds=scaledown_window_seconds,
                    overflow_policy=overflow_policy,
                ),
                model=Deployment,
            ),
        )

    async def pause(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            await self._transport.request(
                "POST", f"/deployments/{_segment(deployment_id)}/pause", model=Deployment
            ),
        )

    async def resume(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            await self._transport.request(
                "POST", f"/deployments/{_segment(deployment_id)}/resume", model=Deployment
            ),
        )

    async def delete(self, deployment_id: str) -> Deployment:
        return cast(
            Deployment,
            await self._transport.request(
                "DELETE", f"/deployments/{_segment(deployment_id)}", model=Deployment
            ),
        )

    async def events(self, deployment_id: str, *, limit: int | None = None) -> DeploymentEventList:
        return cast(
            DeploymentEventList,
            await self._transport.request(
                "GET",
                f"/deployments/{_segment(deployment_id)}/events",
                params={"limit": limit} if limit is not None else None,
                model=DeploymentEventList,
            ),
        )

    async def wait(
        self,
        deployment_id: str,
        *,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
        target_statuses: Collection[str] = ("ready",),
    ) -> Deployment:
        targets = frozenset(target_statuses)
        deadline = time.monotonic() + timeout
        while True:
            deployment = await self.get(deployment_id)
            if deployment.status in targets:
                return deployment
            if deployment.status in _TERMINAL_FAILURE_STATUSES:
                detail = deployment.status_message or "no details"
                raise ModaicError(
                    f"Deployment {deployment_id} entered terminal status "
                    f"{deployment.status!r}: {detail}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModaicTimeoutError(f"Timed out waiting for deployment {deployment_id}.")
            await asyncio.sleep(min(poll_interval, remaining))

    def stream(
        self,
        deployment: str | Deployment,
        *,
        drop_policy: StreamDropPolicy = "fifo",
        questions: StreamQuestions = UNSET,
        stream_url: str | None = None,
    ) -> AsyncDeploymentStream:
        return AsyncDeploymentStream(
            deployments=self,
            deployment=deployment,
            api_key=self._transport._api_key,
            drop_policy=drop_policy,
            questions=questions,
            stream_url=stream_url,
        )
