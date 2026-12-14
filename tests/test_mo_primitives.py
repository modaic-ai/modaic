from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from modaic import (
    AsyncModaic,
    Box,
    BoxAnswer,
    Modaic,
    Question,
    Questions,
    Span,
    SpanAnswer,
)


def handler(request: httpx.Request) -> httpx.Response:
    import json

    body = json.loads(request.content)
    assert body["model"] == "mo-2.1"
    assert body["assets"]["photo"]["data_base64"] == "test-bytes"
    assert body["questions"]["owner"] == {"type": "span", "instructions": "Who?"}
    return httpx.Response(
        200,
        json={
            "model": "mo-2.1",
            "usage": {"input_tokens": 10, "output_tokens": 0},
            "answers": {
                "owner": {
                    "type": "span",
                    "span": {"start": 3, "end": 8, "text": "Alice", "confidence": 0.9},
                    "spans": [{"start": 3, "end": 8, "text": "Alice", "confidence": 0.9}],
                    "confidence": 0.9,
                },
                "location": {
                    "type": "box",
                    "box": {"top": 0, "bottom": 1, "left": 0, "right": 1},
                    "confidence": 0.8,
                },
            },
        },
    )


def parameters() -> dict[str, Any]:
    return dict(
        model="mo-2.1",
        state="😀 Alice photo",
        assets={"photo": {"type": "image", "format": "png", "data_base64": "test-bytes"}},
        questions={
            "owner": Span(instructions="Who?"),
            "location": Box(instructions="Locate photo."),
        },
    )


def test_sync_primitives() -> None:
    with Modaic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    ) as client:
        result = client.decisions.create(**parameters())
    assert isinstance(result.answers["owner"], SpanAnswer)
    assert isinstance(result.answers["location"], BoxAnswer)
    assert result.answers["owner"].span.start == 3
    assert result.answers["owner"].spans[0].text == "Alice"
    assert result.answers["owner"].spans[0].confidence == 0.9


def test_experimental_headers_and_nullability() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Modaic-Experimental-Nullability"] == "true"
        assert request.headers["X-Modaic-Experimental-Sampling"] == "true"
        payload = handler(request).json()
        payload["answers"]["owner"]["p_null"] = 0.7
        return httpx.Response(200, json=payload)

    with Modaic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    ) as client:
        result = client.decisions.create(
            **parameters(), experimental_nullability=True, experimental_sampling=True
        )
    owner = result.answers["owner"]
    assert isinstance(owner, SpanAnswer)
    assert owner.p_null == 0.7
    assert owner.span.text == "Alice"


def test_saved_model_nested_span_before_custom_validation() -> None:
    from pydantic import model_validator

    from modaic import DecisionResponse

    class Review(DecisionResponse):
        owner: Span

        @model_validator(mode="before")
        @classmethod
        def check_projection(cls, value: Any) -> Any:
            answer = value["answers"]["owner"]
            assert answer["type"] == "span"
            assert answer["span"]["text"] == "Alice"
            assert "extraction" not in answer
            return value

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "acme/review",
                "usage": {"input_tokens": 5, "output_tokens": 0},
                "answers": {
                    "owner": {
                        "type": "span",
                        "span": {
                            "start": 3,
                            "end": 8,
                            "text": "Alice",
                            "confidence": 0.9,
                        },
                        "spans": [{"start": 3, "end": 8, "text": "Alice", "confidence": 0.9}],
                        "confidence": 0.9,
                    }
                },
            },
        )

    with Modaic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    ) as client:
        result = client.decisions.create(
            model="acme/review",
            state="😀 Alice",
            response_model=Review,
        )
    assert isinstance(result.owner, Span)
    assert result.owner is result.answers["owner"]
    assert result.owner.span.text == "Alice"


@pytest.mark.asyncio
async def test_async_primitives() -> None:
    async with AsyncModaic(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ) as client:
        result = await client.decisions.create(**parameters())
    assert isinstance(result.answers["owner"], SpanAnswer)


def test_criteria_rejected() -> None:
    for cls in (Span, Box):
        with pytest.raises(ValidationError):
            cls(instructions="Find it", criteria={})


@pytest.mark.parametrize("probability", [0.4, 0.5])
@pytest.mark.parametrize("class_based", [False, True])
@pytest.mark.asyncio
async def test_nullable_extraction(probability: float, class_based: bool) -> None:
    import json

    class Review(Questions):
        owner: Span | None = Question(instructions="Who?")

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["questions"]["owner"] == {"type": "span", "instructions": "Who?"}
        gate = body["questions"]["__modaic_answerable_owner"]
        assert gate["instructions"]["question"]["type"] == "span"
        return httpx.Response(
            200,
            json={
                "model": "mo-2.1",
                "usage": {"input_tokens": 5, "output_tokens": 0},
                "answers": {
                    "owner": {
                        "type": "span",
                        "span": {
                            "start": 3,
                            "end": 8,
                            "text": "Alice",
                            "confidence": 0.9,
                        },
                        "spans": [{"start": 3, "end": 8, "text": "Alice", "confidence": 0.9}],
                        "confidence": 0.9,
                    },
                    "__modaic_answerable_owner": {"type": "noul", "noul": probability},
                },
            },
        )

    async with AsyncModaic(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    ) as client:
        result = await client.decisions.create(
            model="mo-2.1",
            state="😀 Alice",
            questions=Review if class_based else {"owner": Span(instructions="Who?").nullable()},
        )
    owner = result.answers["owner"]
    assert list(result.answers) == ["owner"]
    if class_based:
        assert isinstance(result, Review)
        assert result.owner is owner
    if probability < 0.5:
        assert owner is None
    else:
        assert isinstance(owner, Span)
        assert owner.span.text == "Alice"
        assert owner.name == "owner"
        assert owner.to_question() == {"type": "span", "instructions": "Who?"}
        owner.span.text = "Bob"
        assert owner.model_dump()["span"]["text"] == "Bob"


def test_cli_decision_request(monkeypatch: Any, capsys: Any, tmp_path: Any) -> None:
    import json

    from modaic import cli

    request = parameters()
    request["questions"] = {
        name: question.model_dump() for name, question in request["questions"].items()
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    monkeypatch.setattr(
        cli,
        "_client",
        lambda args: Modaic(
            api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler))
        ),
    )
    assert cli.main(["--json", "predictions", "create", "--request", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["answers"]["owner"]["span"]["text"] == "Alice"


def test_clef_omni_audio_and_video_assets() -> None:
    import json

    from modaic import AudioAsset, Choice, Noul, VideoAsset

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "cloudflare/clef-omni"
        assert body["assets"] == {
            "clip-wav": {"type": "audio", "format": "wav", "data_base64": "UklGRg=="},
            "clip-mp3": {"type": "audio", "format": "mp3", "data_base64": "SUQzAw=="},
            "demo-mp4": {"type": "video", "format": "mp4", "data_base64": "AAAAIGZ0eXA="},
            "demo-webm": {"type": "video", "format": "webm", "data_base64": "GkXfoQ=="},
        }
        assert body["state"] == {"call": "clip-wav", "recording": "demo-mp4"}
        return httpx.Response(
            200,
            json={
                "model": "cloudflare/clef-omni",
                "usage": {"input_tokens": 120, "output_tokens": 0},
                "answers": {
                    "escalated": {"type": "noul", "noul": 0.91},
                    "tone": {
                        "type": "choice",
                        "choice": "calm",
                        "probabilities": {"calm": 0.85, "angry": 0.15},
                        "confidence": 0.85,
                    },
                },
            },
        )

    audio_wav: AudioAsset = {"type": "audio", "format": "wav", "data_base64": "UklGRg=="}
    audio_mp3: AudioAsset = {"type": "audio", "format": "mp3", "data_base64": "SUQzAw=="}
    video_mp4: VideoAsset = {"type": "video", "format": "mp4", "data_base64": "AAAAIGZ0eXA="}
    video_webm: VideoAsset = {"type": "video", "format": "webm", "data_base64": "GkXfoQ=="}

    with Modaic(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    ) as client:
        result = client.predictions.create(
            model="cloudflare/clef-omni",
            state={"call": "clip-wav", "recording": "demo-mp4"},
            assets={
                "clip-wav": audio_wav,
                "clip-mp3": audio_mp3,
                "demo-mp4": video_mp4,
                "demo-webm": video_webm,
            },
            questions={
                "escalated": Noul(instructions="Did clip-wav escalate compared to clip-mp3?"),
                "tone": Choice(
                    instructions="Classify tone in demo-mp4.",
                    criteria={"calm": "Calm delivery", "angry": "Angry delivery like demo-webm"},
                ),
            },
        )
    assert result.nouls["escalated"].noul == 0.91
    assert result.choices["tone"].choice == "calm"
