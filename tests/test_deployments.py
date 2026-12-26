from __future__ import annotations

import asyncio
import io
import json
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal
from unittest.mock import MagicMock

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve

from modaic import (
    AsyncModaic,
    Choice,
    Deployment,
    DeploymentList,
    Modaic,
    ModaicError,
    ModaicTimeoutError,
    Question,
    Questions,
    StreamAsset,
    StreamDroppedEvent,
    StreamErrorEvent,
    StreamReadyEvent,
    StreamResponseEvent,
    cli,
    derive_stream_url,
    pack_stream_frame,
    unpack_stream_frame,
)

DEPLOYMENT_ID = "dp-1234567890"


def _deployment_payload(
    *,
    status: str = "ready",
    status_message: str | None = None,
    direct_endpoint_url: str | None = "https://dp-demo.api.modaic.dev/v1/systemone",
    name: str = "prod-triage",
    min_replicas: int = 1,
    max_replicas: int = 4,
    network_tier: str | None = "standard",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": DEPLOYMENT_ID,
        "modelId": "mo-fast-1.2",
        "workspace": {"id": "ws-1", "kind": "org", "slug": "acme"},
        "name": name,
        "status": status,
        "statusMessage": status_message,
        "modelKind": "base",
        "requestedModel": "mo-fast-1.2",
        "baseModel": "mo-fast-1.2",
        "repositoryId": None,
        "repositoryPath": None,
        "requestedRevision": None,
        "resolvedCommitSha": None,
        "hasTunedAdapter": False,
        "tunedMode": None,
        "region": "us-east",
        "regions": ["us-east"],
        "gpu": "H100",
        "scaleToZero": False,
        "scaling": {
            "minReplicas": min_replicas,
            "maxReplicas": max_replicas,
            "bufferContainers": 1,
            "totalMinReplicas": min_replicas,
            "totalMaxReplicas": max_replicas,
            "targetConcurrency": 8,
            "maxConcurrency": 16,
            "scaledownWindowSeconds": 120,
        },
        "overflowPolicy": "queue",
        "endpointUrl": "https://api.modaic.dev/v1/deployments/dp-1234567890/systemone",
        "directEndpointUrl": direct_endpoint_url,
        "billing": {
            "hourlyRateCents": 450,
            "totalBilledSeconds": 3600,
            "totalBilledCents": 450,
            "lastBilledAt": "2026-04-01T00:00:00Z",
        },
        "liveStats": {"activeReplicas": 1},
        "readyAt": "2026-04-01T00:01:00Z" if status == "ready" else None,
        "pausedAt": "2026-04-01T00:02:00Z" if status == "paused" else None,
        "deletedAt": "2026-04-01T00:03:00Z" if status == "deleted" else None,
        "createdAt": "2026-04-01T00:00:00Z",
        "updatedAt": "2026-04-01T00:01:00Z",
    }
    if network_tier is not None:
        payload["networkTier"] = network_tier
    return payload


def _decision_response_payload(choice: str = "yes") -> dict[str, Any]:
    return {
        "id": "dec-1",
        "model": "mo-fast-1.2",
        "answers": {
            "urgent": {
                "type": "choice",
                "choice": choice,
                "probabilities": {"yes": 0.91, "no": 0.09},
                "confidence": 0.91,
            }
        },
        "usage": {"input_tokens": 12, "output_tokens": 1, "total_tokens": 13},
    }


class TriageQuestions(Questions):
    urgent: Literal["yes", "no"] = Question(
        instructions="Is this ticket urgent?",
        criteria={"yes": "Immediate action needed", "no": "Can wait"},
    )


# -- URL & binary frame helpers ----------------------------------------------


def test_derive_stream_url() -> None:
    assert (
        derive_stream_url("https://dp-abc.api.modaic.dev/v1/systemone")
        == "wss://dp-abc.api.modaic.dev/v1/systemone/stream"
    )
    assert (
        derive_stream_url("http://127.0.0.1:9000/v1/systemone/")
        == "ws://127.0.0.1:9000/v1/systemone/stream"
    )
    assert (
        derive_stream_url("wss://dp-abc.api.modaic.dev/v1/systemone/stream")
        == "wss://dp-abc.api.modaic.dev/v1/systemone/stream"
    )
    with pytest.raises(ValueError, match="Unsupported deployment endpoint URL scheme"):
        derive_stream_url("ftp://example.com/stream")


def test_pack_and_unpack_stream_frame() -> None:
    part0 = b"\xff\xd8\xff\xe0RAW-JPEG-0\xff\xd9"
    part1 = b"\x89PNG\r\n\x1a\nRAW-PNG-1"
    header = {
        "id": "req-1",
        "drop_policy": "fifo",
        "request": {
            "state": {"frame": 1},
            "assets": {
                "cam0": {"type": "image", "format": "jpeg", "part": 0, "bytes": len(part0)},
                "cam1": {
                    "type": "image",
                    "format": "png",
                    "part": 1,
                    "bytes": len(part1),
                    "cache": True,
                },
            },
        },
    }
    packed = pack_stream_frame(header, [part0, part1])
    decoded_header, decoded_parts = unpack_stream_frame(packed)
    assert decoded_header == header
    assert decoded_parts == [part0, part1]


# -- Sync & Async HTTP CRUD / lifecycle tests --------------------------------


def test_sync_deployments_crud_and_lifecycle() -> None:
    requests: list[httpx.Request] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        requests.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/deployments/options":
            return httpx.Response(
                200,
                json={
                    "models": [{"id": "mo-fast-1.2", "gpus": ["H100"]}],
                    "regions": [{"id": "us-east"}],
                    "networkTiers": ["standard", "low_latency"],
                    "maxReplicasPerWorkspace": 16,
                },
            )
        if request.method == "POST" and path == "/api/v1/deployments":
            body = json.loads(request.content)
            return httpx.Response(
                202,
                json={
                    "deployment": _deployment_payload(
                        status="provisioning",
                        network_tier=body.get("networkTier", "standard"),
                    )
                },
            )
        if request.method == "GET" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}":
            poll_count += 1
            status = "provisioning" if poll_count == 1 else "ready"
            return httpx.Response(200, json=_deployment_payload(status=status))
        if request.method == "GET" and path == "/api/v1/deployments":
            return httpx.Response(200, json={"deployments": [_deployment_payload()]})
        if request.method == "PATCH" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}":
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json=_deployment_payload(
                    name="renamed",
                    min_replicas=2,
                    max_replicas=8,
                    network_tier=body.get("networkTier", "standard"),
                ),
            )
        if request.method == "POST" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}/pause":
            return httpx.Response(200, json=_deployment_payload(status="paused"))
        if request.method == "POST" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}/resume":
            return httpx.Response(200, json=_deployment_payload(status="ready"))
        if request.method == "GET" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}/events":
            return httpx.Response(
                200,
                json={
                    "events": [
                        {
                            "id": "ev-1",
                            "type": "ready",
                            "message": "Replica healthy",
                            "createdAt": "2026-04-01T00:01:00Z",
                        }
                    ]
                },
            )
        if request.method == "DELETE" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}":
            return httpx.Response(200, json=_deployment_payload(status="deleted"))
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with Modaic(
        api_key="test-key",
        http_client=httpx.Client(
            base_url="https://example.test/api/v1",
            transport=httpx.MockTransport(handler),
        ),
    ) as client:
        options = client.deployments.options()
        assert options.network_tiers == ["standard", "low_latency"]
        assert options.max_replicas_per_workspace == 16
        assert options.models[0]["id"] == "mo-fast-1.2"

        created = client.deployments.create(
            workspace="acme",
            model="mo-fast-1.2",
            name="prod-triage",
            region="us-east",
            gpu="H100",
            network_tier="low_latency",
            scale_to_zero=False,
            min_replicas=1,
            max_replicas=4,
            buffer_containers=1,
            target_concurrency=8,
            max_concurrency=16,
            scaledown_window_seconds=120,
            overflow_policy="queue",
            idempotency_key="idem-dep-1",
        )
        assert created.id == DEPLOYMENT_ID
        assert created.status == "provisioning"
        assert created.network_tier == "low_latency"
        assert created.direct_endpoint_url == "https://dp-demo.api.modaic.dev/v1/systemone"

        ready = client.deployments.create(
            workspace="acme",
            model="mo-fast-1.2",
            wait=True,
            wait_timeout=5.0,
            poll_interval=0.01,
        )
        assert ready.status == "ready"
        assert poll_count == 2

        listed = client.deployments.list(
            workspace="acme",
            status="ready",
            model="mo-fast-1.2",
            include_deleted=True,
            limit=10,
            offset=5,
        )
        assert len(listed.deployments) == 1
        assert listed.deployments[0].id == DEPLOYMENT_ID

        fetched = client.deployments.get(DEPLOYMENT_ID)
        assert fetched.scaling is not None
        assert fetched.scaling.min_replicas == 1
        assert fetched.billing is not None
        assert fetched.billing.hourly_rate_cents == 450

        updated = client.deployments.update(
            DEPLOYMENT_ID,
            name="renamed",
            regions=["us-east", "us-west"],
            network_tier="standard",
            scale_to_zero=True,
            min_replicas=2,
            max_replicas=8,
        )
        assert updated.name == "renamed"
        assert updated.network_tier == "standard"
        assert updated.scaling is not None
        assert updated.scaling.max_replicas == 8

        paused = client.deployments.pause(DEPLOYMENT_ID)
        assert paused.status == "paused"

        resumed = client.deployments.resume(DEPLOYMENT_ID)
        assert resumed.status == "ready"

        events = client.deployments.events(DEPLOYMENT_ID, limit=5)
        assert len(events.events) == 1
        assert events.events[0].type == "ready"

        deleted = client.deployments.delete(DEPLOYMENT_ID)
        assert deleted.status == "deleted"

    # Verify wire payloads and headers
    create_req = requests[1]
    assert create_req.headers["idempotency-key"] == "idem-dep-1"
    assert json.loads(create_req.content) == {
        "workspace": "acme",
        "model": "mo-fast-1.2",
        "name": "prod-triage",
        "region": "us-east",
        "gpu": "H100",
        "networkTier": "low_latency",
        "scaleToZero": False,
        "minReplicas": 1,
        "maxReplicas": 4,
        "bufferContainers": 1,
        "targetConcurrency": 8,
        "maxConcurrency": 16,
        "scaledownWindowSeconds": 120,
        "overflowPolicy": "queue",
    }

    list_req = next(
        r for r in requests if r.method == "GET" and r.url.path == "/api/v1/deployments"
    )
    assert dict(list_req.url.params) == {
        "workspace": "acme",
        "status": "ready",
        "model": "mo-fast-1.2",
        "includeDeleted": "true",
        "limit": "10",
        "offset": "5",
    }

    patch_req = next(r for r in requests if r.method == "PATCH")
    assert json.loads(patch_req.content) == {
        "name": "renamed",
        "regions": ["us-east", "us-west"],
        "networkTier": "standard",
        "scaleToZero": True,
        "minReplicas": 2,
        "maxReplicas": 8,
    }

    # Verify default network_tier when omitted from server payload and wire omission when None
    default_dep = Deployment.model_validate(_deployment_payload(network_tier=None))
    assert default_dep.network_tier == "standard"
    create_wait_req = requests[2]
    assert "networkTier" not in json.loads(create_wait_req.content)


def test_sync_wait_timeout_and_terminal_failure() -> None:
    with (
        Modaic(
            api_key="test-key",
            http_client=httpx.Client(
                base_url="https://example.test/api/v1",
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(200, json=_deployment_payload(status="provisioning"))
                ),
            ),
        ) as client,
        pytest.raises(ModaicTimeoutError),
    ):
        client.deployments.wait(DEPLOYMENT_ID, timeout=0.03, poll_interval=0.01)

    with (
        Modaic(
            api_key="test-key",
            http_client=httpx.Client(
                base_url="https://example.test/api/v1",
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json=_deployment_payload(status="failed", status_message="OOM during load"),
                    )
                ),
            ),
        ) as client,
        pytest.raises(ModaicError, match="OOM during load"),
    ):
        client.deployments.wait(DEPLOYMENT_ID, timeout=1.0, poll_interval=0.01)


@pytest.mark.asyncio
async def test_async_deployments_crud_and_lifecycle() -> None:
    poll_count = 0
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        requests.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/deployments/options":
            return httpx.Response(
                200,
                json={"models": [], "regions": ["us-east"], "maxReplicasPerWorkspace": 8},
            )
        if request.method == "POST" and path == "/api/v1/deployments":
            return httpx.Response(
                202, json={"deployment": _deployment_payload(status="provisioning")}
            )
        if request.method == "GET" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}":
            poll_count += 1
            return httpx.Response(
                200,
                json=_deployment_payload(status="provisioning" if poll_count == 1 else "ready"),
            )
        if request.method == "GET" and path == "/api/v1/deployments":
            return httpx.Response(200, json={"deployments": [_deployment_payload()]})
        if request.method == "PATCH" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}":
            return httpx.Response(200, json=_deployment_payload(name="async-updated"))
        if request.method == "POST" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}/pause":
            return httpx.Response(200, json=_deployment_payload(status="paused"))
        if request.method == "POST" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}/resume":
            return httpx.Response(200, json=_deployment_payload(status="ready"))
        if request.method == "GET" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}/events":
            return httpx.Response(200, json={"events": [{"id": "ev-1", "type": "created"}]})
        if request.method == "DELETE" and path == f"/api/v1/deployments/{DEPLOYMENT_ID}":
            return httpx.Response(200, json=_deployment_payload(status="deleted"))
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    async with AsyncModaic(
        api_key="test-key",
        http_client=httpx.AsyncClient(
            base_url="https://example.test/api/v1",
            transport=httpx.MockTransport(handler),
        ),
    ) as client:
        options = await client.deployments.options()
        assert options.max_replicas_per_workspace == 8
        assert options.network_tiers == []
        created = await client.deployments.create(
            workspace="acme",
            model="mo-fast-1.2",
            network_tier="low_latency",
            wait=True,
            wait_timeout=5.0,
            poll_interval=0.01,
        )
        assert created.status == "ready"
        assert poll_count == 2
        assert len((await client.deployments.list(workspace="acme")).deployments) == 1
        assert (await client.deployments.get(DEPLOYMENT_ID)).id == DEPLOYMENT_ID
        assert (
            await client.deployments.update(
                DEPLOYMENT_ID, name="async-updated", network_tier="standard"
            )
        ).name == "async-updated"
        assert (await client.deployments.pause(DEPLOYMENT_ID)).status == "paused"
        assert (await client.deployments.resume(DEPLOYMENT_ID)).status == "ready"
        assert len((await client.deployments.events(DEPLOYMENT_ID, limit=10)).events) == 1
        assert (await client.deployments.delete(DEPLOYMENT_ID)).status == "deleted"

    post_req = next(
        r for r in requests if r.method == "POST" and r.url.path == "/api/v1/deployments"
    )
    assert json.loads(post_req.content)["networkTier"] == "low_latency"
    patch_req = next(r for r in requests if r.method == "PATCH")
    assert json.loads(patch_req.content) == {"name": "async-updated", "networkTier": "standard"}


# -- Real local WebSocket server helpers -------------------------------------


class _RecordedServerState:
    def __init__(self) -> None:
        self.auth_headers: list[str | None] = []
        self.text_envelopes: list[dict[str, Any]] = []
        self.binary_frames: list[tuple[dict[str, Any], list[bytes]]] = []


async def _ws_handler(ws: ServerConnection, state: _RecordedServerState) -> None:
    state.auth_headers.append(ws.request.headers.get("Authorization") if ws.request else None)
    await ws.send(
        json.dumps(
            {
                "type": "ready",
                "protocol": "systemone-ws-v1",
                "session_cache_enabled": True,
                "max_hot_assets": 16,
                "max_ram_bytes": 134217728,
            }
        )
    )
    async for message in ws:
        if isinstance(message, bytes):
            header, parts = unpack_stream_frame(message)
            state.binary_frames.append((header, parts))
            envelope = header
        else:
            envelope = json.loads(message)
            state.text_envelopes.append(envelope)

        req_id = envelope["id"]
        req_state = envelope["request"]["state"]
        drop_policy = envelope.get("drop_policy", "fifo")

        if isinstance(req_state, dict) and req_state.get("trigger_error"):
            await ws.send(
                json.dumps(
                    {
                        "type": "error",
                        "id": req_id,
                        "error": {
                            "type": "missing_cached_asset",
                            "message": "Asset not in session cache",
                            "missing": ["frame_0"],
                        },
                    }
                )
            )
            continue

        if drop_policy == "latest" and isinstance(req_state, dict) and req_state.get("supersede"):
            await ws.send(
                json.dumps(
                    {
                        "type": "dropped",
                        "id": req_id,
                        "superseded_by": "req-newer",
                    }
                )
            )
            continue

        choice = "no" if isinstance(req_state, dict) and req_state.get("calm") else "yes"
        await ws.send(
            json.dumps(
                {
                    "type": "response",
                    "id": req_id,
                    "response": _decision_response_payload(choice=choice),
                }
            )
        )


@asynccontextmanager
async def _async_ws_server() -> AsyncIterator[tuple[str, _RecordedServerState]]:
    state = _RecordedServerState()
    async with serve(lambda ws: _ws_handler(ws, state), "127.0.0.1", 0) as server:
        sock = next(iter(server.sockets))
        port = sock.getsockname()[1]
        yield f"http://127.0.0.1:{port}/v1/systemone", state


@contextmanager
def _sync_ws_server() -> Iterator[tuple[str, _RecordedServerState]]:
    state = _RecordedServerState()
    loop = asyncio.new_event_loop()
    ready_event = threading.Event()
    stop_future: asyncio.Future[None] = loop.create_future()
    url_holder: list[str] = []

    async def runner() -> None:
        async with serve(lambda ws: _ws_handler(ws, state), "127.0.0.1", 0) as server:
            sock = next(iter(server.sockets))
            port = sock.getsockname()[1]
            url_holder.append(f"http://127.0.0.1:{port}/v1/systemone")
            ready_event.set()
            await stop_future

    thread = threading.Thread(target=loop.run_until_complete, args=(runner(),), daemon=True)
    thread.start()
    ready_event.wait(timeout=5.0)
    try:
        yield url_holder[0], state
    finally:
        loop.call_soon_threadsafe(stop_future.set_result, None)
        thread.join(timeout=5.0)
        loop.close()


# -- Real WebSocket streaming tests (Async & Sync) ---------------------------


@pytest.mark.asyncio
async def test_async_deployment_stream_full_protocol_and_pipeline() -> None:
    raw_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF-RAW-BYTES\xff\xd9"
    async with _async_ws_server() as (endpoint_url, server_state):
        lifecycle: list[str] = []

        def http_handler(request: httpx.Request) -> httpx.Response:
            lifecycle.append(f"{request.method} {request.url.path}")
            if request.method == "POST" and request.url.path == "/api/v1/deployments":
                return httpx.Response(
                    202,
                    json={
                        "deployment": _deployment_payload(
                            status="provisioning", direct_endpoint_url=endpoint_url
                        )
                    },
                )
            if (
                request.method == "GET"
                and request.url.path == f"/api/v1/deployments/{DEPLOYMENT_ID}"
            ):
                return httpx.Response(
                    200,
                    json=_deployment_payload(status="ready", direct_endpoint_url=endpoint_url),
                )
            if (
                request.method == "DELETE"
                and request.url.path == f"/api/v1/deployments/{DEPLOYMENT_ID}"
            ):
                return httpx.Response(
                    200,
                    json=_deployment_payload(status="deleted", direct_endpoint_url=endpoint_url),
                )
            raise AssertionError(f"Unexpected HTTP request: {request.method} {request.url}")

        async with AsyncModaic(
            api_key="ws-secret-async",
            http_client=httpx.AsyncClient(
                base_url="https://example.test/api/v1",
                transport=httpx.MockTransport(http_handler),
            ),
        ) as client:
            # 1. Create + wait
            dep = await client.deployments.create(
                workspace="acme",
                model="mo-fast-1.2",
                wait=True,
                poll_interval=0.01,
            )
            assert dep.status == "ready"

            # 2. Stream over real local WebSocket
            async with client.deployments.stream(
                dep.id,
                drop_policy="latest",
                questions={
                    "urgent": Choice(instructions="Urgent?", criteria={"yes": "y", "no": "n"})
                },
            ) as stream:
                assert isinstance(stream.ready, StreamReadyEvent)
                assert stream.ready.protocol == "systemone-ws-v1"

                # Text JSON frame via decide()
                res = await stream.decide(state={"ticket": "server down"})
                assert res.answers["urgent"].choice == "yes"

                # Typed Questions subclass via decide()
                typed_res = await stream.decide(
                    state={"ticket": "typo", "calm": True},
                    questions=TriageQuestions,
                )
                assert isinstance(typed_res, TriageQuestions)
                assert typed_res.urgent == "no"

                # Binary "part" frame with raw JPEG bytes (zero base64!)
                bin_req_id = await stream.send(
                    state={"frame": 42},
                    assets={"camera": StreamAsset(data=raw_jpeg, format="jpeg", type="image")},
                )
                bin_event = await stream.recv()
                assert isinstance(bin_event, StreamResponseEvent)
                assert bin_event.id == bin_req_id

                # drop_policy="latest" -> StreamDroppedEvent
                drop_id = await stream.send(state={"supersede": True})
                drop_event = await stream.recv()
                assert isinstance(drop_event, StreamDroppedEvent)
                assert drop_event.id == drop_id
                assert drop_event.superseded_by == "req-newer"

                # StreamErrorEvent via recv() and via decide()
                err_id = await stream.send(state={"trigger_error": True})
                err_event = await stream.recv()
                assert isinstance(err_event, StreamErrorEvent)
                assert err_event.id == err_id
                assert err_event.error.type == "missing_cached_asset"
                assert err_event.error.missing == ["frame_0"]

                with pytest.raises(ModaicError, match="Asset not in session cache"):
                    await stream.decide(state={"trigger_error": True})

            # 3. Delete
            deleted = await client.deployments.delete(dep.id)
            assert deleted.status == "deleted"

        assert server_state.auth_headers == ["Bearer ws-secret-async"]
        assert len(server_state.binary_frames) == 1
        bin_header, bin_parts = server_state.binary_frames[0]
        assert bin_parts == [raw_jpeg]
        cam_meta = bin_header["request"]["assets"]["camera"]
        assert cam_meta == {
            "type": "image",
            "format": "jpeg",
            "part": 0,
            "bytes": len(raw_jpeg),
        }
        assert "data_base64" not in cam_meta
        assert lifecycle == [
            "POST /api/v1/deployments",
            f"GET /api/v1/deployments/{DEPLOYMENT_ID}",
            f"GET /api/v1/deployments/{DEPLOYMENT_ID}",
            f"DELETE /api/v1/deployments/{DEPLOYMENT_ID}",
        ]


def test_sync_deployment_stream_full_protocol_and_pipeline() -> None:
    raw_jpeg = b"\xff\xd8\xff\xe0SYNC-RAW-JPEG\xff\xd9"
    with _sync_ws_server() as (endpoint_url, server_state):

        def http_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/api/v1/deployments":
                return httpx.Response(
                    202,
                    json={
                        "deployment": _deployment_payload(
                            status="ready", direct_endpoint_url=endpoint_url
                        )
                    },
                )
            if (
                request.method == "GET"
                and request.url.path == f"/api/v1/deployments/{DEPLOYMENT_ID}"
            ):
                return httpx.Response(
                    200,
                    json=_deployment_payload(status="ready", direct_endpoint_url=endpoint_url),
                )
            if (
                request.method == "DELETE"
                and request.url.path == f"/api/v1/deployments/{DEPLOYMENT_ID}"
            ):
                return httpx.Response(
                    200,
                    json=_deployment_payload(status="deleted", direct_endpoint_url=endpoint_url),
                )
            raise AssertionError(f"Unexpected HTTP request: {request.method} {request.url}")

        with Modaic(
            api_key="ws-secret-sync",
            http_client=httpx.Client(
                base_url="https://example.test/api/v1",
                transport=httpx.MockTransport(http_handler),
            ),
        ) as client:
            dep = client.deployments.create(
                workspace="acme", model="mo-fast-1.2", wait=True, poll_interval=0.01
            )
            with client.deployments.stream(
                dep,
                drop_policy="latest",
                questions=TriageQuestions,
            ) as stream:
                assert stream.ready.protocol == "systemone-ws-v1"
                assert stream.ready.protocol == "systemone-ws-v1"

                # decide() with Questions subclass
                typed = stream.decide(state={"msg": "urgent outage"})
                assert isinstance(typed, TriageQuestions)
                assert typed.urgent == "yes"

                # Binary "part" frame with raw JPEG bytes
                req_id = stream.send(
                    state={"frame": 7},
                    assets={"img": StreamAsset(data=raw_jpeg, format="jpeg", type="image")},
                )
                ev = stream.recv()
                assert isinstance(ev, StreamResponseEvent)
                assert ev.id == req_id

                # Dropped frame
                drop_id = stream.send(state={"supersede": True})
                dropped = stream.recv()
                assert isinstance(dropped, StreamDroppedEvent)
                assert dropped.id == drop_id
                assert dropped.superseded_by == "req-newer"

                # Error frame
                err_id = stream.send(state={"trigger_error": True})
                err = stream.recv()
                assert isinstance(err, StreamErrorEvent)
                assert err.id == err_id
                assert err.error.type == "missing_cached_asset"

            deleted = client.deployments.delete(dep.id)
            assert deleted.status == "deleted"

        assert server_state.auth_headers == ["Bearer ws-secret-sync"]
        assert len(server_state.binary_frames) == 1
        bin_header, bin_parts = server_state.binary_frames[0]
        assert bin_parts == [raw_jpeg]
        assert bin_header["request"]["assets"]["img"] == {
            "type": "image",
            "format": "jpeg",
            "part": 0,
            "bytes": len(raw_jpeg),
        }


# -- CLI tests ---------------------------------------------------------------


def test_cli_deployments_create_id_only_list_get_delete(monkeypatch: Any, capsys: Any) -> None:
    deployment = Deployment.model_validate(_deployment_payload())
    deployment_list = DeploymentList.model_validate({"deployments": [_deployment_payload()]})

    client = MagicMock()
    client.__enter__.return_value = client
    client.deployments.create.return_value = deployment
    client.deployments.update.return_value = deployment
    client.deployments.list.return_value = deployment_list
    client.deployments.get.return_value = deployment
    client.deployments.delete.return_value = deployment
    monkeypatch.setattr(cli, "_client", lambda args: client)

    # create --id-only --wait --network-tier
    assert (
        cli.main(
            [
                "deployments",
                "create",
                "--workspace",
                "acme",
                "--model",
                "mo-fast-1.2",
                "--network-tier",
                "low_latency",
                "--wait",
                "--id-only",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == DEPLOYMENT_ID
    create_kwargs = client.deployments.create.call_args.kwargs
    assert create_kwargs["workspace"] == "acme"
    assert create_kwargs["model"] == "mo-fast-1.2"
    assert create_kwargs["network_tier"] == "low_latency"
    assert create_kwargs["wait"] is True

    # update --network-tier
    assert (
        cli.main(
            [
                "deployments",
                "update",
                DEPLOYMENT_ID,
                "--network-tier",
                "standard",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["id"] == DEPLOYMENT_ID
    client.deployments.update.assert_called_once_with(DEPLOYMENT_ID, network_tier="standard")

    # invalid --network-tier rejected by argparse
    with pytest.raises(SystemExit):
        cli.main(
            [
                "deployments",
                "create",
                "--workspace",
                "acme",
                "--model",
                "mo-fast-1.2",
                "--network-tier",
                "ultra",
            ]
        )

    # list --json
    assert (
        cli.main(
            [
                "deployments",
                "list",
                "--workspace",
                "acme",
                "--include-deleted",
                "--json",
            ]
        )
        == 0
    )
    listed_out = json.loads(capsys.readouterr().out)
    assert listed_out["deployments"][0]["id"] == DEPLOYMENT_ID
    assert client.deployments.list.call_args.kwargs["include_deleted"] is True

    # get
    assert cli.main(["deployments", "get", DEPLOYMENT_ID, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == DEPLOYMENT_ID
    client.deployments.get.assert_called_once_with(DEPLOYMENT_ID)

    # delete
    assert cli.main(["deployments", "delete", DEPLOYMENT_ID, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == DEPLOYMENT_ID
    client.deployments.delete.assert_called_once_with(DEPLOYMENT_ID)


def test_cli_deployments_stream_jsonl_over_real_ws(monkeypatch: Any, capsys: Any) -> None:
    with _sync_ws_server() as (endpoint_url, _server_state):
        client = Modaic(
            api_key="cli-ws-key",
            http_client=httpx.Client(
                base_url="https://example.test/api/v1",
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json=_deployment_payload(status="ready", direct_endpoint_url=endpoint_url),
                    )
                ),
            ),
        )
        monkeypatch.setattr(cli, "_client", lambda args: client)
        stdin_lines = "\n".join(
            [
                json.dumps(
                    {
                        "id": "line-1",
                        "state": {"ticket": "urgent"},
                        "questions": {
                            "urgent": {
                                "type": "choice",
                                "instructions": "Urgent?",
                                "criteria": {"yes": "y", "no": "n"},
                            }
                        },
                    }
                ),
                json.dumps(
                    {
                        "id": "line-2",
                        "state": {"ticket": "minor", "calm": True},
                        "questions": {
                            "urgent": {
                                "type": "choice",
                                "instructions": "Urgent?",
                                "criteria": {"yes": "y", "no": "n"},
                            }
                        },
                    }
                ),
            ]
        )
        monkeypatch.setattr(cli.sys, "stdin", io.StringIO(stdin_lines + "\n"))

        assert cli.main(["deployments", "stream", DEPLOYMENT_ID, "--drop-policy", "latest"]) == 0
        out_lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
        assert len(out_lines) == 2
        assert out_lines[0]["type"] == "response"
        assert out_lines[0]["id"] == "line-1"
        assert out_lines[0]["response"]["answers"]["urgent"]["choice"] == "yes"
        assert out_lines[1]["type"] == "response"
        assert out_lines[1]["id"] == "line-2"
        assert out_lines[1]["response"]["answers"]["urgent"]["choice"] == "no"
