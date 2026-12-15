from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeVar, cast, overload
from urllib.parse import quote

from pydantic import BaseModel

from ._progress import JobProgress
from ._questions import Questions, prepare
from ._transport import AsyncTransport, SyncTransport
from .errors import ModaicTimeoutError
from .types import (
    BatchDecision,
    BatchDecisionList,
    BranchList,
    CommitDetails,
    CommitList,
    CommitResult,
    CreatedModel,
    CurrentUser,
    DecisionList,
    DecisionResponse,
    Example,
    ExampleIngestResponse,
    ExampleInput,
    ExamplePage,
    ExampleSummary,
    InlineAsset,
    InlineExample,
    InstructionOptimization,
    InstructionOptimizationList,
    InstructionOptimizationLogs,
    JsonValue,
    Model,
    ModelList,
    Nullable,
    QuestionLike,
    ReasoningEffort,
    RepositoryFileContents,
    RepositoryFileList,
    Tag,
    TagList,
    _Question,
)


class _Unset:
    pass


UNSET = _Unset()
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
ResponseT = TypeVar("ResponseT", bound=BaseModel)
QuestionsT = TypeVar("QuestionsT", bound=Questions)


class Identity:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def me(self) -> CurrentUser:
        return cast(CurrentUser, self._transport.request("GET", "/me", model=CurrentUser))


class AsyncIdentity:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def me(self) -> CurrentUser:
        return cast(CurrentUser, await self._transport.request("GET", "/me", model=CurrentUser))


def _questions_payload(questions: Mapping[str, QuestionLike | Mapping[str, Any]]) -> dict[str, Any]:
    if any(isinstance(q, Nullable) for q in questions.values()):
        raise TypeError("Nullable questions are request-local; pass them to decisions.create")
    return {
        name: question.to_question() if isinstance(question, _Question) else question
        for name, question in questions.items()
    }


def _segment(value: str) -> str:
    return quote(value, safe="")


def _model_path(repo: str, suffix: str = "") -> str:
    """Build a named model route from ``workspace/model``."""
    try:
        workspace, model = repo.split("/", 1)
    except ValueError as exc:
        raise ValueError("Model repositories must use the workspace/model form.") from exc
    if not workspace or not model or "/" in model:
        raise ValueError("Model repositories must use the workspace/model form.")
    return f"/models/{_segment(workspace)}/{_segment(model)}{suffix}"


def _headers(
    idempotency_key: str | None,
    *,
    experimental_nullability: bool = False,
    experimental_sampling: bool = False,
) -> dict[str, str] | None:
    headers = {
        **({"idempotency-key": idempotency_key} if idempotency_key else {}),
        **({"X-Modaic-Experimental-Nullability": "true"} if experimental_nullability else {}),
        **({"X-Modaic-Experimental-Sampling": "true"} if experimental_sampling else {}),
    }
    return headers or None


def _decision_payload(
    *,
    state: JsonValue,
    model: str,
    questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset,
    revision: str | _Unset,
    example_id: str | _Unset,
    capture: bool | _Unset,
    reasoning_effort: ReasoningEffort | _Unset,
    assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
) -> dict[str, Any]:
    body: dict[str, Any] = {"state": state, "model": model}
    if not isinstance(questions, _Unset):
        body["questions"] = _questions_payload(questions)
    if not isinstance(revision, _Unset):
        body["revision"] = revision
    if not isinstance(example_id, _Unset):
        body["example_id"] = example_id
    if not isinstance(capture, _Unset):
        body["capture"] = capture
    if not isinstance(reasoning_effort, _Unset):
        body["reasoning_effort"] = reasoning_effort
    if not isinstance(assets, _Unset):
        body["assets"] = dict(assets)
    return body


def _example_payload(example: ExampleInput | Mapping[str, Any]) -> dict[str, Any]:
    body = dict(example)
    annotation = body.get("annotation")
    if isinstance(annotation, Mapping):
        converted = dict(annotation)
        if "ground_truth" in converted:
            converted["groundTruth"] = converted.pop("ground_truth")
        if "ground_reasoning" in converted:
            converted["groundReasoning"] = converted.pop("ground_reasoning")
        body["annotation"] = converted
    return body


def _validate_selection(
    example_ids: Sequence[str] | _Unset,
    examples: Sequence[InlineExample | Mapping[str, Any]] | _Unset,
    scope: str | _Unset,
) -> None:
    supplied = sum(not isinstance(value, _Unset) for value in (example_ids, examples, scope))
    if supplied != 1:
        raise ValueError("Provide exactly one of example_ids, examples, or scope='all'.")


class Decisions:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    @overload
    def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: type[QuestionsT],
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        idempotency_key: str | None = None,
    ) -> QuestionsT: ...

    @overload
    def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[ResponseT],
        idempotency_key: str | None = None,
    ) -> ResponseT: ...

    @overload
    def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[DecisionResponse] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> DecisionResponse: ...

    def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[BaseModel] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> Any:
        if (
            questions is not UNSET
            and not isinstance(questions, Mapping)
            and not (isinstance(questions, type) and issubclass(questions, Questions))
        ):
            raise TypeError("questions must be a dictionary or Questions class")
        questions, response_model = prepare(questions, response_model)
        # Any pydantic model is accepted, not just DecisionResponse subclasses,
        # so a caller can declare the exact shape they want. ``BaseModel``
        # itself is excluded: pydantic refuses to validate into it, and the
        # error it raises deep in parsing is far less legible than this one.
        if (
            not isinstance(response_model, type)
            or not issubclass(response_model, BaseModel)
            or response_model is BaseModel
        ):
            raise TypeError("response_model must be a pydantic BaseModel subclass")
        return cast(
            Any,
            self._transport.request(
                "POST",
                "/systemone",
                json=_decision_payload(
                    state=state,
                    model=model,
                    questions=cast(Any, questions),
                    revision=revision,
                    example_id=example_id,
                    capture=capture,
                    reasoning_effort=reasoning_effort,
                    assets=assets,
                ),
                headers=_headers(
                    idempotency_key,
                    experimental_nullability=experimental_nullability,
                    experimental_sampling=experimental_sampling,
                ),
                model=response_model,
            ),
        )


class AsyncDecisions:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    @overload
    async def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: type[QuestionsT],
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        idempotency_key: str | None = None,
    ) -> QuestionsT: ...

    @overload
    async def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[ResponseT],
        idempotency_key: str | None = None,
    ) -> ResponseT: ...

    @overload
    async def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[DecisionResponse] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> DecisionResponse: ...

    async def create(
        self,
        *,
        state: JsonValue,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[BaseModel] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> Any:
        if (
            questions is not UNSET
            and not isinstance(questions, Mapping)
            and not (isinstance(questions, type) and issubclass(questions, Questions))
        ):
            raise TypeError("questions must be a dictionary or Questions class")
        questions, response_model = prepare(questions, response_model)
        # Any pydantic model is accepted, not just DecisionResponse subclasses,
        # so a caller can declare the exact shape they want. ``BaseModel``
        # itself is excluded: pydantic refuses to validate into it, and the
        # error it raises deep in parsing is far less legible than this one.
        if (
            not isinstance(response_model, type)
            or not issubclass(response_model, BaseModel)
            or response_model is BaseModel
        ):
            raise TypeError("response_model must be a pydantic BaseModel subclass")
        return cast(
            Any,
            await self._transport.request(
                "POST",
                "/systemone",
                json=_decision_payload(
                    state=state,
                    model=model,
                    questions=cast(Any, questions),
                    revision=revision,
                    example_id=example_id,
                    capture=capture,
                    reasoning_effort=reasoning_effort,
                    assets=assets,
                ),
                headers=_headers(
                    idempotency_key,
                    experimental_nullability=experimental_nullability,
                    experimental_sampling=experimental_sampling,
                ),
                model=response_model,
            ),
        )


class ModelDecisions:
    def __init__(self, decisions: Decisions, model: str) -> None:
        self._decisions = decisions
        self._model = model

    @overload
    def create(
        self,
        *,
        state: JsonValue,
        questions: type[QuestionsT],
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        idempotency_key: str | None = None,
    ) -> QuestionsT: ...

    @overload
    def create(
        self,
        *,
        state: JsonValue,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[ResponseT],
        idempotency_key: str | None = None,
    ) -> ResponseT: ...

    @overload
    def create(
        self,
        *,
        state: JsonValue,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[DecisionResponse] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> DecisionResponse: ...

    def create(
        self,
        *,
        state: JsonValue,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[BaseModel] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> Any:
        return self._decisions.create(
            state=state,
            model=self._model,
            questions=questions,
            revision=revision,
            example_id=example_id,
            capture=capture,
            reasoning_effort=reasoning_effort,
            assets=assets,
            experimental_nullability=experimental_nullability,
            experimental_sampling=experimental_sampling,
            idempotency_key=idempotency_key,
            response_model=response_model,
        )


class AsyncModelDecisions:
    def __init__(self, decisions: AsyncDecisions, model: str) -> None:
        self._decisions = decisions
        self._model = model

    @overload
    async def create(
        self,
        *,
        state: JsonValue,
        questions: type[QuestionsT],
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        idempotency_key: str | None = None,
    ) -> QuestionsT: ...

    @overload
    async def create(
        self,
        *,
        state: JsonValue,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[ResponseT],
        idempotency_key: str | None = None,
    ) -> ResponseT: ...

    @overload
    async def create(
        self,
        *,
        state: JsonValue,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[DecisionResponse] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> DecisionResponse: ...

    async def create(
        self,
        *,
        state: JsonValue,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]]
        | type[Questions]
        | _Unset = UNSET,
        revision: str | _Unset = UNSET,
        example_id: str | _Unset = UNSET,
        capture: bool | _Unset = UNSET,
        reasoning_effort: ReasoningEffort | _Unset = UNSET,
        assets: Mapping[str, InlineAsset | JsonValue] | _Unset = UNSET,
        experimental_nullability: bool = False,
        experimental_sampling: bool = False,
        response_model: type[BaseModel] = DecisionResponse,
        idempotency_key: str | None = None,
    ) -> Any:
        return await self._decisions.create(
            state=state,
            model=self._model,
            questions=questions,
            revision=revision,
            example_id=example_id,
            capture=capture,
            reasoning_effort=reasoning_effort,
            assets=assets,
            experimental_nullability=experimental_nullability,
            experimental_sampling=experimental_sampling,
            idempotency_key=idempotency_key,
            response_model=response_model,
        )


class Models:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def list(self) -> ModelList:
        return cast(ModelList, self._transport.request("GET", "/models", model=ModelList))

    def create(
        self,
        *,
        workspace: str,
        slug: str,
        description: str | _Unset = UNSET,
        default_branch: str | _Unset = UNSET,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
    ) -> CreatedModel[ModelDecisions, ModelExamples, ModelJobs]:
        body: dict[str, Any] = {"workspace": workspace, "slug": slug, "model": model}
        if not isinstance(description, _Unset):
            body["description"] = description
        if not isinstance(default_branch, _Unset):
            body["defaultBranch"] = default_branch
        if not isinstance(questions, _Unset):
            body["questions"] = _questions_payload(questions)
        result = cast(
            CreatedModel[ModelDecisions, ModelExamples, ModelJobs],
            self._transport.request("POST", "/models", json=body, model=CreatedModel),
        )
        result._bind_decisions(
            ModelDecisions(Decisions(self._transport), f"{result.workspace}/{result.slug}")
        )
        result._bind_resources(
            ModelExamples(Examples(self._transport), f"{result.workspace}/{result.slug}"),
            ModelJobs(self._transport, f"{result.workspace}/{result.slug}"),
        )
        return result

    def get(
        self, *, workspace: str, model: str, revision: str | None = None
    ) -> Model[ModelDecisions, ModelExamples, ModelJobs]:
        path = f"/models/{_segment(workspace)}/{_segment(model)}"
        result = cast(
            Model[ModelDecisions, ModelExamples, ModelJobs],
            self._transport.request(
                "GET",
                path,
                params={"revision": revision} if revision is not None else None,
                model=Model,
            ),
        )
        result._bind_decisions(
            ModelDecisions(Decisions(self._transport), f"{result.workspace.slug}/{result.slug}")
        )
        result._bind_resources(
            ModelExamples(Examples(self._transport), f"{result.workspace.slug}/{result.slug}"),
            ModelJobs(self._transport, f"{result.workspace.slug}/{result.slug}"),
        )
        return result

    def update(
        self,
        repo: str,
        *,
        branch: str | None = None,
        description: str | None | _Unset = UNSET,
        model: str | _Unset = UNSET,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
        message: str | _Unset = UNSET,
        discard_optimized_instructions: bool | _Unset = UNSET,
        expected_head_sha: str | _Unset = UNSET,
    ) -> Model[ModelDecisions, ModelExamples, ModelJobs]:
        body: dict[str, Any] = {}
        # Replacing optimized instructions requires explicit opt-in.
        for key, value in (
            ("description", description),
            ("model", model),
            ("message", message),
            ("discardOptimizedInstructions", discard_optimized_instructions),
            # Optimistic concurrency: the head the caller last read. A stale
            # value fails with ``409 expected_head_mismatch`` instead of
            # overwriting newer commits.
            ("expectedHeadSha", expected_head_sha),
        ):
            if not isinstance(value, _Unset):
                body[key] = value
        if not isinstance(questions, _Unset):
            body["questions"] = _questions_payload(questions)
        params = {"branch": branch} if branch is not None else None
        result = cast(
            Model[ModelDecisions, ModelExamples, ModelJobs],
            self._transport.request(
                "PATCH", _model_path(repo), params=params, json=body, model=Model
            ),
        )
        result._bind_decisions(
            ModelDecisions(Decisions(self._transport), f"{result.workspace.slug}/{result.slug}")
        )
        result._bind_resources(
            ModelExamples(Examples(self._transport), f"{result.workspace.slug}/{result.slug}"),
            ModelJobs(self._transport, f"{result.workspace.slug}/{result.slug}"),
        )
        return result

    def delete(self, repo: str) -> None:
        self._transport.request("DELETE", _model_path(repo))

    # -- Version control -------------------------------------------------
    # Every model is a Git repository. Branches carry ongoing work, tags name
    # commits you want to keep (an improved instruction set, a release), and a rollback
    # moves a branch back to an earlier commit by committing its tree again,
    # checkpoint and metrics included.

    def list_files(
        self,
        model_id: str,
        *,
        revision: str | None = None,
        path: str | None = None,
        recursive: bool | None = None,
    ) -> RepositoryFileList:
        return cast(
            RepositoryFileList,
            self._transport.request(
                "GET",
                _model_path(model_id, "/files"),
                params={
                    key: value
                    for key, value in (
                        ("revision", revision),
                        ("path", path),
                        ("recursive", None if recursive is None else str(recursive).lower()),
                    )
                    if value is not None
                },
                model=RepositoryFileList,
            ),
        )

    def get_file(
        self, model_id: str, file_path: str, *, revision: str | None = None
    ) -> RepositoryFileContents:
        encoded = "/".join(_segment(part) for part in file_path.split("/"))
        return cast(
            RepositoryFileContents,
            self._transport.request(
                "GET",
                _model_path(model_id, f"/files/{encoded}"),
                params={"revision": revision} if revision is not None else None,
                model=RepositoryFileContents,
            ),
        )

    def list_branches(self, model_id: str) -> BranchList:
        return cast(
            BranchList,
            self._transport.request("GET", _model_path(model_id, "/branches"), model=BranchList),
        )

    def create_branch(
        self, model_id: str, *, name: str, source_ref: str | _Unset = UNSET
    ) -> CommitResult:
        body: dict[str, Any] = {"name": name}
        if not isinstance(source_ref, _Unset):
            body["sourceRef"] = source_ref
        created = self._transport.request("POST", _model_path(model_id, "/branches"), json=body)
        return CommitResult(
            commitSha=created.get("commitSha", ""), branch=created["branch"], previousSha=None
        )

    def delete_branch(self, model_id: str, name: str) -> None:
        self._transport.request("DELETE", _model_path(model_id, f"/branches/{_segment(name)}"))

    def list_commits(self, model_id: str, *, branch: str | None = None) -> CommitList:
        params = {"branch": branch} if branch is not None else None
        return cast(
            CommitList,
            self._transport.request(
                "GET", _model_path(model_id, "/commits"), params=params, model=CommitList
            ),
        )

    def get_commit(self, model_id: str, commit_sha: str) -> CommitDetails:
        return cast(
            CommitDetails,
            self._transport.request(
                "GET",
                _model_path(model_id, f"/commits/{_segment(commit_sha)}"),
                model=CommitDetails,
            ),
        )

    def commit(
        self,
        model_id: str,
        *,
        branch: str,
        message: str,
        expected_head_sha: str,
        changes: Sequence[Mapping[str, Any]],
    ) -> CommitResult:
        return cast(
            CommitResult,
            self._transport.request(
                "POST",
                _model_path(model_id, "/commits"),
                json={
                    "branch": branch,
                    "message": message,
                    "expectedHeadSha": expected_head_sha,
                    "changes": list(changes),
                },
                model=CommitResult,
            ),
        )

    def list_tags(self, model_id: str) -> TagList:
        return cast(
            TagList,
            self._transport.request("GET", _model_path(model_id, "/tags"), model=TagList),
        )

    def create_tag(self, model_id: str, *, name: str, commit_sha: str) -> Tag:
        return cast(
            Tag,
            self._transport.request(
                "POST",
                _model_path(model_id, "/tags"),
                json={"name": name, "commitSha": commit_sha},
                model=Tag,
            ),
        )

    def delete_tag(self, model_id: str, name: str) -> None:
        self._transport.request("DELETE", _model_path(model_id, f"/tags/{_segment(name)}"))

    def rollback(
        self,
        model_id: str,
        *,
        branch: str,
        target_commit_sha: str,
        expected_head_sha: str,
        message: str | _Unset = UNSET,
    ) -> CommitResult:
        """Move ``branch`` back to ``target_commit_sha`` with a new commit.

        The target's files, including ``model.json`` with its checkpoint and
        metrics, become the branch head again. ``expected_head_sha`` must be
        the branch's current head; otherwise the API answers ``409``.
        """
        body: dict[str, Any] = {
            "branch": branch,
            "targetCommitSha": target_commit_sha,
            "expectedHeadSha": expected_head_sha,
        }
        if not isinstance(message, _Unset):
            body["message"] = message
        return cast(
            CommitResult,
            self._transport.request(
                "POST", _model_path(model_id, "/rollbacks"), json=body, model=CommitResult
            ),
        )


class AsyncModels:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def list(self) -> ModelList:
        return cast(ModelList, await self._transport.request("GET", "/models", model=ModelList))

    async def create(
        self,
        *,
        workspace: str,
        slug: str,
        description: str | _Unset = UNSET,
        default_branch: str | _Unset = UNSET,
        model: str,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
    ) -> CreatedModel[AsyncModelDecisions, AsyncModelExamples, AsyncModelJobs]:
        body: dict[str, Any] = {"workspace": workspace, "slug": slug, "model": model}
        if not isinstance(description, _Unset):
            body["description"] = description
        if not isinstance(default_branch, _Unset):
            body["defaultBranch"] = default_branch
        if not isinstance(questions, _Unset):
            body["questions"] = _questions_payload(questions)
        result = cast(
            CreatedModel[AsyncModelDecisions, AsyncModelExamples, AsyncModelJobs],
            await self._transport.request("POST", "/models", json=body, model=CreatedModel),
        )
        result._bind_decisions(
            AsyncModelDecisions(
                AsyncDecisions(self._transport), f"{result.workspace}/{result.slug}"
            )
        )
        result._bind_resources(
            AsyncModelExamples(AsyncExamples(self._transport), f"{result.workspace}/{result.slug}"),
            AsyncModelJobs(self._transport, f"{result.workspace}/{result.slug}"),
        )
        return result

    async def get(
        self, *, workspace: str, model: str, revision: str | None = None
    ) -> Model[AsyncModelDecisions, AsyncModelExamples, AsyncModelJobs]:
        path = f"/models/{_segment(workspace)}/{_segment(model)}"
        result = cast(
            Model[AsyncModelDecisions, AsyncModelExamples, AsyncModelJobs],
            await self._transport.request(
                "GET",
                path,
                params={"revision": revision} if revision is not None else None,
                model=Model,
            ),
        )
        result._bind_decisions(
            AsyncModelDecisions(
                AsyncDecisions(self._transport), f"{result.workspace.slug}/{result.slug}"
            )
        )
        result._bind_resources(
            AsyncModelExamples(
                AsyncExamples(self._transport), f"{result.workspace.slug}/{result.slug}"
            ),
            AsyncModelJobs(self._transport, f"{result.workspace.slug}/{result.slug}"),
        )
        return result

    async def update(
        self,
        repo: str,
        *,
        branch: str | None = None,
        description: str | None | _Unset = UNSET,
        model: str | _Unset = UNSET,
        questions: Mapping[str, QuestionLike | Mapping[str, Any]] | _Unset = UNSET,
        message: str | _Unset = UNSET,
        discard_optimized_instructions: bool | _Unset = UNSET,
        expected_head_sha: str | _Unset = UNSET,
    ) -> Model[AsyncModelDecisions, AsyncModelExamples, AsyncModelJobs]:
        body: dict[str, Any] = {}
        # Replacing optimized instructions requires explicit opt-in.
        for key, value in (
            ("description", description),
            ("model", model),
            ("message", message),
            ("discardOptimizedInstructions", discard_optimized_instructions),
            # Optimistic concurrency: the head the caller last read. A stale
            # value fails with ``409 expected_head_mismatch`` instead of
            # overwriting newer commits.
            ("expectedHeadSha", expected_head_sha),
        ):
            if not isinstance(value, _Unset):
                body[key] = value
        if not isinstance(questions, _Unset):
            body["questions"] = _questions_payload(questions)
        params = {"branch": branch} if branch is not None else None
        result = cast(
            Model[AsyncModelDecisions, AsyncModelExamples, AsyncModelJobs],
            await self._transport.request(
                "PATCH", _model_path(repo), params=params, json=body, model=Model
            ),
        )
        result._bind_decisions(
            AsyncModelDecisions(
                AsyncDecisions(self._transport), f"{result.workspace.slug}/{result.slug}"
            )
        )
        result._bind_resources(
            AsyncModelExamples(
                AsyncExamples(self._transport), f"{result.workspace.slug}/{result.slug}"
            ),
            AsyncModelJobs(self._transport, f"{result.workspace.slug}/{result.slug}"),
        )
        return result

    async def delete(self, repo: str) -> None:
        await self._transport.request("DELETE", _model_path(repo))

    # -- Version control -------------------------------------------------
    # Every model is a Git repository. Branches carry ongoing work, tags name
    # commits you want to keep (an improved instruction set, a release), and a rollback
    # moves a branch back to an earlier commit by committing its tree again,
    # checkpoint and metrics included.

    async def list_files(
        self,
        model_id: str,
        *,
        revision: str | None = None,
        path: str | None = None,
        recursive: bool | None = None,
    ) -> RepositoryFileList:
        return cast(
            RepositoryFileList,
            await self._transport.request(
                "GET",
                _model_path(model_id, "/files"),
                params={
                    key: value
                    for key, value in (
                        ("revision", revision),
                        ("path", path),
                        ("recursive", None if recursive is None else str(recursive).lower()),
                    )
                    if value is not None
                },
                model=RepositoryFileList,
            ),
        )

    async def get_file(
        self, model_id: str, file_path: str, *, revision: str | None = None
    ) -> RepositoryFileContents:
        encoded = "/".join(_segment(part) for part in file_path.split("/"))
        return cast(
            RepositoryFileContents,
            await self._transport.request(
                "GET",
                _model_path(model_id, f"/files/{encoded}"),
                params={"revision": revision} if revision is not None else None,
                model=RepositoryFileContents,
            ),
        )

    async def list_branches(self, model_id: str) -> BranchList:
        return cast(
            BranchList,
            await self._transport.request(
                "GET", _model_path(model_id, "/branches"), model=BranchList
            ),
        )

    async def create_branch(
        self, model_id: str, *, name: str, source_ref: str | _Unset = UNSET
    ) -> CommitResult:
        body: dict[str, Any] = {"name": name}
        if not isinstance(source_ref, _Unset):
            body["sourceRef"] = source_ref
        created = await self._transport.request(
            "POST", _model_path(model_id, "/branches"), json=body
        )
        return CommitResult(
            commitSha=created.get("commitSha", ""), branch=created["branch"], previousSha=None
        )

    async def delete_branch(self, model_id: str, name: str) -> None:
        await self._transport.request(
            "DELETE", _model_path(model_id, f"/branches/{_segment(name)}")
        )

    async def list_commits(self, model_id: str, *, branch: str | None = None) -> CommitList:
        params = {"branch": branch} if branch is not None else None
        return cast(
            CommitList,
            await self._transport.request(
                "GET", _model_path(model_id, "/commits"), params=params, model=CommitList
            ),
        )

    async def get_commit(self, model_id: str, commit_sha: str) -> CommitDetails:
        return cast(
            CommitDetails,
            await self._transport.request(
                "GET",
                _model_path(model_id, f"/commits/{_segment(commit_sha)}"),
                model=CommitDetails,
            ),
        )

    async def commit(
        self,
        model_id: str,
        *,
        branch: str,
        message: str,
        expected_head_sha: str,
        changes: Sequence[Mapping[str, Any]],
    ) -> CommitResult:
        return cast(
            CommitResult,
            await self._transport.request(
                "POST",
                _model_path(model_id, "/commits"),
                json={
                    "branch": branch,
                    "message": message,
                    "expectedHeadSha": expected_head_sha,
                    "changes": list(changes),
                },
                model=CommitResult,
            ),
        )

    async def list_tags(self, model_id: str) -> TagList:
        return cast(
            TagList,
            await self._transport.request("GET", _model_path(model_id, "/tags"), model=TagList),
        )

    async def create_tag(self, model_id: str, *, name: str, commit_sha: str) -> Tag:
        return cast(
            Tag,
            await self._transport.request(
                "POST",
                _model_path(model_id, "/tags"),
                json={"name": name, "commitSha": commit_sha},
                model=Tag,
            ),
        )

    async def delete_tag(self, model_id: str, name: str) -> None:
        await self._transport.request("DELETE", _model_path(model_id, f"/tags/{_segment(name)}"))

    async def rollback(
        self,
        model_id: str,
        *,
        branch: str,
        target_commit_sha: str,
        expected_head_sha: str,
        message: str | _Unset = UNSET,
    ) -> CommitResult:
        """Move ``branch`` back to ``target_commit_sha`` with a new commit.

        The target's files, including ``model.json`` with its checkpoint and
        metrics, become the branch head again. ``expected_head_sha`` must be
        the branch's current head; otherwise the API answers ``409``.
        """
        body: dict[str, Any] = {
            "branch": branch,
            "targetCommitSha": target_commit_sha,
            "expectedHeadSha": expected_head_sha,
        }
        if not isinstance(message, _Unset):
            body["message"] = message
        return cast(
            CommitResult,
            await self._transport.request(
                "POST", _model_path(model_id, "/rollbacks"), json=body, model=CommitResult
            ),
        )


class Examples:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def ingest(
        self, repo: str, *, examples: Sequence[ExampleInput | Mapping[str, Any]]
    ) -> ExampleIngestResponse:
        body = {"examples": [_example_payload(example) for example in examples]}
        return cast(
            ExampleIngestResponse,
            self._transport.request(
                "POST",
                _model_path(repo, "/examples"),
                json=body,
                model=ExampleIngestResponse,
            ),
        )

    def list(self, repo: str, *, page: int = 1, page_size: int = 30) -> ExamplePage:
        return cast(
            ExamplePage,
            self._transport.request(
                "GET",
                _model_path(repo, "/examples"),
                params={"page": page, "pageSize": page_size},
                model=ExamplePage,
            ),
        )

    def summary(self, repo: str) -> ExampleSummary:
        return cast(
            ExampleSummary,
            self._transport.request(
                "GET",
                _model_path(repo, "/examples/summary"),
                model=ExampleSummary,
            ),
        )

    def get(self, example_id: str) -> Example:
        path = f"/examples/{_segment(example_id)}"
        return cast(Example, self._transport.request("GET", path, model=Example))

    def annotate(
        self,
        example_id: str,
        *,
        ground_truth: Mapping[str, JsonValue] | _Unset = UNSET,
        ground_reasoning: str | _Unset = UNSET,
    ) -> Example:
        body: dict[str, Any] = {}
        if not isinstance(ground_truth, _Unset):
            body["groundTruth"] = ground_truth
        if not isinstance(ground_reasoning, _Unset):
            body["groundReasoning"] = ground_reasoning
        path = f"/examples/{_segment(example_id)}/annotation"
        return cast(Example, self._transport.request("PATCH", path, json=body, model=Example))

    def list_predictions(self, example_id: str) -> DecisionList:
        path = f"/examples/{_segment(example_id)}/predictions"
        return cast(DecisionList, self._transport.request("GET", path, model=DecisionList))


class AsyncExamples:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def ingest(
        self, repo: str, *, examples: Sequence[ExampleInput | Mapping[str, Any]]
    ) -> ExampleIngestResponse:
        body = {"examples": [_example_payload(example) for example in examples]}
        return cast(
            ExampleIngestResponse,
            await self._transport.request(
                "POST",
                _model_path(repo, "/examples"),
                json=body,
                model=ExampleIngestResponse,
            ),
        )

    async def list(self, repo: str, *, page: int = 1, page_size: int = 30) -> ExamplePage:
        return cast(
            ExamplePage,
            await self._transport.request(
                "GET",
                _model_path(repo, "/examples"),
                params={"page": page, "pageSize": page_size},
                model=ExamplePage,
            ),
        )

    async def summary(self, repo: str) -> ExampleSummary:
        return cast(
            ExampleSummary,
            await self._transport.request(
                "GET",
                _model_path(repo, "/examples/summary"),
                model=ExampleSummary,
            ),
        )

    async def get(self, example_id: str) -> Example:
        path = f"/examples/{_segment(example_id)}"
        return cast(Example, await self._transport.request("GET", path, model=Example))

    async def annotate(
        self,
        example_id: str,
        *,
        ground_truth: Mapping[str, JsonValue] | _Unset = UNSET,
        ground_reasoning: str | _Unset = UNSET,
    ) -> Example:
        body: dict[str, Any] = {}
        if not isinstance(ground_truth, _Unset):
            body["groundTruth"] = ground_truth
        if not isinstance(ground_reasoning, _Unset):
            body["groundReasoning"] = ground_reasoning
        path = f"/examples/{_segment(example_id)}/annotation"
        return cast(Example, await self._transport.request("PATCH", path, json=body, model=Example))

    async def list_predictions(self, example_id: str) -> DecisionList:
        path = f"/examples/{_segment(example_id)}/predictions"
        return cast(DecisionList, await self._transport.request("GET", path, model=DecisionList))


class ModelExamples:
    def __init__(self, examples: Examples, model_id: str) -> None:
        self._examples = examples
        self._model_id = model_id

    def ingest(
        self, *, examples: Sequence[ExampleInput | Mapping[str, Any]]
    ) -> ExampleIngestResponse:
        return self._examples.ingest(self._model_id, examples=examples)

    def list(self, *, page: int = 1, page_size: int = 30) -> ExamplePage:
        return self._examples.list(self._model_id, page=page, page_size=page_size)

    def summary(self) -> ExampleSummary:
        return self._examples.summary(self._model_id)

    def get(self, example_id: str) -> Example:
        return self._examples.get(example_id)

    def annotate(
        self,
        example_id: str,
        *,
        ground_truth: Mapping[str, JsonValue] | _Unset = UNSET,
        ground_reasoning: str | _Unset = UNSET,
    ) -> Example:
        return self._examples.annotate(
            example_id,
            ground_truth=ground_truth,
            ground_reasoning=ground_reasoning,
        )

    def list_predictions(self, example_id: str) -> DecisionList:
        return self._examples.list_predictions(example_id)


class AsyncModelExamples:
    def __init__(self, examples: AsyncExamples, model_id: str) -> None:
        self._examples = examples
        self._model_id = model_id

    async def ingest(
        self, *, examples: Sequence[ExampleInput | Mapping[str, Any]]
    ) -> ExampleIngestResponse:
        return await self._examples.ingest(self._model_id, examples=examples)

    async def list(self, *, page: int = 1, page_size: int = 30) -> ExamplePage:
        return await self._examples.list(self._model_id, page=page, page_size=page_size)

    async def summary(self) -> ExampleSummary:
        return await self._examples.summary(self._model_id)

    async def get(self, example_id: str) -> Example:
        return await self._examples.get(example_id)

    async def annotate(
        self,
        example_id: str,
        *,
        ground_truth: Mapping[str, JsonValue] | _Unset = UNSET,
        ground_reasoning: str | _Unset = UNSET,
    ) -> Example:
        return await self._examples.annotate(
            example_id,
            ground_truth=ground_truth,
            ground_reasoning=ground_reasoning,
        )

    async def list_predictions(self, example_id: str) -> DecisionList:
        return await self._examples.list_predictions(example_id)


class ModelBatchDecisions:
    def __init__(self, jobs: BatchDecisions, model_id: str) -> None:
        self._jobs = jobs
        self._model_id = model_id

    def create(
        self,
        *,
        idempotency_key: str,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        example_ids: Sequence[str] | _Unset = UNSET,
        examples: Sequence[InlineExample | Mapping[str, Any]] | _Unset = UNSET,
        scope: Literal["all"] | _Unset = UNSET,
    ) -> BatchDecision:
        return self._jobs.create(
            self._model_id,
            idempotency_key=idempotency_key,
            branch=branch,
            source_commit_sha=source_commit_sha,
            example_ids=example_ids,
            examples=examples,
            scope=scope,
        )

    def list(self, *, limit: int = 20) -> BatchDecisionList:
        return self._jobs.list(self._model_id, limit=limit)


class AsyncModelBatchDecisions:
    def __init__(self, jobs: AsyncBatchDecisions, model_id: str) -> None:
        self._jobs = jobs
        self._model_id = model_id

    async def create(
        self,
        *,
        idempotency_key: str,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        example_ids: Sequence[str] | _Unset = UNSET,
        examples: Sequence[InlineExample | Mapping[str, Any]] | _Unset = UNSET,
        scope: Literal["all"] | _Unset = UNSET,
    ) -> BatchDecision:
        return await self._jobs.create(
            self._model_id,
            idempotency_key=idempotency_key,
            branch=branch,
            source_commit_sha=source_commit_sha,
            example_ids=example_ids,
            examples=examples,
            scope=scope,
        )

    async def list(self, *, limit: int = 20) -> BatchDecisionList:
        return await self._jobs.list(self._model_id, limit=limit)


class ModelInstructionOptimizations:
    def __init__(self, jobs: InstructionOptimizations, model_id: str) -> None:
        self._jobs = jobs
        self._model_id = model_id

    def create(
        self,
        *,
        training_file: str,
        validation_file: str | _Unset = UNSET,
        eval_only_dataset: str | _Unset = UNSET,
        destination: str | _Unset = UNSET,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        max_metric_calls: int | _Unset = UNSET,
        idempotency_key: str,
        reflection_model: str | _Unset = UNSET,
        reflection_minibatch_size: int | _Unset = UNSET,
        seed: int = 0,
    ) -> InstructionOptimization:
        return self._jobs.create(
            self._model_id,
            training_file=training_file,
            validation_file=validation_file,
            eval_only_dataset=eval_only_dataset,
            destination=destination,
            branch=branch,
            source_commit_sha=source_commit_sha,
            max_metric_calls=max_metric_calls,
            idempotency_key=idempotency_key,
            reflection_model=reflection_model,
            reflection_minibatch_size=reflection_minibatch_size,
            seed=seed,
        )

    def list(self, *, limit: int = 20) -> InstructionOptimizationList:
        return self._jobs.list(self._model_id, limit=limit)


class AsyncModelInstructionOptimizations:
    def __init__(self, jobs: AsyncInstructionOptimizations, model_id: str) -> None:
        self._jobs = jobs
        self._model_id = model_id

    async def create(
        self,
        *,
        training_file: str,
        validation_file: str | _Unset = UNSET,
        eval_only_dataset: str | _Unset = UNSET,
        destination: str | _Unset = UNSET,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        max_metric_calls: int | _Unset = UNSET,
        idempotency_key: str,
        reflection_model: str | _Unset = UNSET,
        reflection_minibatch_size: int | _Unset = UNSET,
        seed: int = 0,
    ) -> InstructionOptimization:
        return await self._jobs.create(
            self._model_id,
            training_file=training_file,
            validation_file=validation_file,
            eval_only_dataset=eval_only_dataset,
            destination=destination,
            branch=branch,
            source_commit_sha=source_commit_sha,
            max_metric_calls=max_metric_calls,
            idempotency_key=idempotency_key,
            reflection_model=reflection_model,
            reflection_minibatch_size=reflection_minibatch_size,
            seed=seed,
        )

    async def list(self, *, limit: int = 20) -> InstructionOptimizationList:
        return await self._jobs.list(self._model_id, limit=limit)


class ModelJobs:
    def __init__(self, transport: SyncTransport, model_id: str) -> None:
        self.instruction_optimizations = ModelInstructionOptimizations(
            InstructionOptimizations(transport), model_id
        )
        self.batch_predictions = ModelBatchDecisions(BatchDecisions(transport), model_id)
        self.batch_decisions = self.batch_predictions


class AsyncModelJobs:
    def __init__(self, transport: AsyncTransport, model_id: str) -> None:
        self.instruction_optimizations = AsyncModelInstructionOptimizations(
            AsyncInstructionOptimizations(transport), model_id
        )
        self.batch_predictions = AsyncModelBatchDecisions(AsyncBatchDecisions(transport), model_id)
        self.batch_decisions = self.batch_predictions


class BatchDecisions:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def create(
        self,
        model_id: str,
        *,
        idempotency_key: str,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        example_ids: Sequence[str] | _Unset = UNSET,
        examples: Sequence[InlineExample | Mapping[str, Any]] | _Unset = UNSET,
        scope: Literal["all"] | _Unset = UNSET,
    ) -> BatchDecision:
        _validate_selection(example_ids, examples, scope)
        body: dict[str, Any] = {"branch": branch}
        if not isinstance(source_commit_sha, _Unset):
            body["sourceCommitSha"] = source_commit_sha
        if not isinstance(example_ids, _Unset):
            body["exampleIds"] = list(example_ids)
        if not isinstance(examples, _Unset):
            body["examples"] = list(examples)
        if not isinstance(scope, _Unset):
            body["scope"] = scope
        return cast(
            BatchDecision,
            self._transport.request(
                "POST",
                _model_path(model_id, "/batch-predictions"),
                json=body,
                headers=_headers(idempotency_key),
                model=BatchDecision,
            ),
        )

    def list(self, model_id: str, *, limit: int = 20) -> BatchDecisionList:
        return cast(
            BatchDecisionList,
            self._transport.request(
                "GET",
                _model_path(model_id, "/batch-predictions"),
                params={"limit": limit},
                model=BatchDecisionList,
            ),
        )

    def get(self, batch_prediction_id: str) -> BatchDecision:
        return cast(
            BatchDecision,
            self._transport.request(
                "GET", f"/batch-predictions/{_segment(batch_prediction_id)}", model=BatchDecision
            ),
        )

    def cancel(self, batch_prediction_id: str) -> None:
        self._transport.request("DELETE", f"/batch-predictions/{_segment(batch_prediction_id)}")

    def wait(
        self,
        batch_prediction_id: str,
        *,
        poll_interval: float = 1.0,
        timeout: float = 300.0,
        progress: bool = False,
    ) -> BatchDecision:
        deadline = time.monotonic() + timeout
        with JobProgress(progress) as display:
            while True:
                job = self.get(batch_prediction_id)
                display.update(job)
                if job.status in TERMINAL_STATUSES:
                    return job
                if time.monotonic() >= deadline:
                    raise ModaicTimeoutError(
                        f"Timed out waiting for batch decision {batch_prediction_id}."
                    )
                time.sleep(poll_interval)


class AsyncBatchDecisions:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def create(
        self,
        model_id: str,
        *,
        idempotency_key: str,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        example_ids: Sequence[str] | _Unset = UNSET,
        examples: Sequence[InlineExample | Mapping[str, Any]] | _Unset = UNSET,
        scope: Literal["all"] | _Unset = UNSET,
    ) -> BatchDecision:
        _validate_selection(example_ids, examples, scope)
        body: dict[str, Any] = {"branch": branch}
        if not isinstance(source_commit_sha, _Unset):
            body["sourceCommitSha"] = source_commit_sha
        if not isinstance(example_ids, _Unset):
            body["exampleIds"] = list(example_ids)
        if not isinstance(examples, _Unset):
            body["examples"] = list(examples)
        if not isinstance(scope, _Unset):
            body["scope"] = scope
        return cast(
            BatchDecision,
            await self._transport.request(
                "POST",
                _model_path(model_id, "/batch-predictions"),
                json=body,
                headers=_headers(idempotency_key),
                model=BatchDecision,
            ),
        )

    async def list(self, model_id: str, *, limit: int = 20) -> BatchDecisionList:
        return cast(
            BatchDecisionList,
            await self._transport.request(
                "GET",
                _model_path(model_id, "/batch-predictions"),
                params={"limit": limit},
                model=BatchDecisionList,
            ),
        )

    async def get(self, batch_prediction_id: str) -> BatchDecision:
        return cast(
            BatchDecision,
            await self._transport.request(
                "GET", f"/batch-predictions/{_segment(batch_prediction_id)}", model=BatchDecision
            ),
        )

    async def cancel(self, batch_prediction_id: str) -> None:
        await self._transport.request(
            "DELETE", f"/batch-predictions/{_segment(batch_prediction_id)}"
        )

    async def wait(
        self,
        batch_prediction_id: str,
        *,
        poll_interval: float = 1.0,
        timeout: float = 300.0,
        progress: bool = False,
    ) -> BatchDecision:
        deadline = time.monotonic() + timeout
        with JobProgress(progress) as display:
            while True:
                job = await self.get(batch_prediction_id)
                display.update(job)
                if job.status in TERMINAL_STATUSES:
                    return job
                if time.monotonic() >= deadline:
                    raise ModaicTimeoutError(
                        f"Timed out waiting for batch decision {batch_prediction_id}."
                    )
                await asyncio.sleep(poll_interval)


class InstructionOptimizations:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def create(
        self,
        model: str,
        *,
        training_file: str,
        validation_file: str | _Unset = UNSET,
        eval_only_dataset: str | _Unset = UNSET,
        destination: str | _Unset = UNSET,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        max_metric_calls: int | _Unset = UNSET,
        idempotency_key: str,
        reflection_model: str | _Unset = UNSET,
        reflection_minibatch_size: int | _Unset = UNSET,
        seed: int = 0,
    ) -> InstructionOptimization:
        reflection: dict[str, Any] = {"seed": seed}
        if not isinstance(reflection_model, _Unset):
            reflection["model"] = reflection_model
        if not isinstance(reflection_minibatch_size, _Unset):
            reflection["minibatchSize"] = reflection_minibatch_size
        body: dict[str, Any] = {
            "branch": branch,
            "model": model,
            "training_file": training_file,
            "reflection": reflection,
        }
        for field, value in (
            ("sourceCommitSha", source_commit_sha),
            ("validation_file", validation_file),
            ("eval_only_dataset", eval_only_dataset),
            ("destination", destination),
        ):
            if not isinstance(value, _Unset):
                body[field] = value
        # Optional: without it the API sizes the budget to the validation split.
        if not isinstance(max_metric_calls, _Unset):
            body["budget"] = {"maxMetricCalls": max_metric_calls}
        return cast(
            InstructionOptimization,
            self._transport.request(
                "POST",
                "/instruction-optimizations",
                json=body,
                headers=_headers(idempotency_key),
                model=InstructionOptimization,
            ),
        )

    def list(self, model_id: str, *, limit: int = 20) -> InstructionOptimizationList:
        return cast(
            InstructionOptimizationList,
            self._transport.request(
                "GET",
                _model_path(model_id, "/instruction-optimizations"),
                params={"limit": limit},
                model=InstructionOptimizationList,
            ),
        )

    def get(self, instruction_optimization_id: str) -> InstructionOptimization:
        return cast(
            InstructionOptimization,
            self._transport.request(
                "GET",
                f"/instruction-optimizations/{_segment(instruction_optimization_id)}",
                model=InstructionOptimization,
            ),
        )

    def logs(self, instruction_optimization_id: str) -> InstructionOptimizationLogs:
        return cast(
            InstructionOptimizationLogs,
            self._transport.request(
                "GET",
                f"/instruction-optimizations/{_segment(instruction_optimization_id)}/logs",
                model=InstructionOptimizationLogs,
            ),
        )

    def cancel(self, instruction_optimization_id: str) -> None:
        self._transport.request(
            "DELETE", f"/instruction-optimizations/{_segment(instruction_optimization_id)}"
        )

    def wait(
        self,
        instruction_optimization_id: str,
        *,
        poll_interval: float = 1.0,
        timeout: float = 900.0,
        progress: bool = False,
    ) -> InstructionOptimization:
        deadline = time.monotonic() + timeout
        with JobProgress(progress) as display:
            while True:
                job = self.get(instruction_optimization_id)
                display.update(job)
                if job.status in TERMINAL_STATUSES:
                    return job
                if time.monotonic() >= deadline:
                    raise ModaicTimeoutError(
                        "Timed out waiting for instruction optimization "
                        f"{instruction_optimization_id}."
                    )
                time.sleep(poll_interval)


class AsyncInstructionOptimizations:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def create(
        self,
        model: str,
        *,
        training_file: str,
        validation_file: str | _Unset = UNSET,
        eval_only_dataset: str | _Unset = UNSET,
        destination: str | _Unset = UNSET,
        branch: str = "main",
        source_commit_sha: str | _Unset = UNSET,
        max_metric_calls: int | _Unset = UNSET,
        idempotency_key: str,
        reflection_model: str | _Unset = UNSET,
        reflection_minibatch_size: int | _Unset = UNSET,
        seed: int = 0,
    ) -> InstructionOptimization:
        reflection: dict[str, Any] = {"seed": seed}
        if not isinstance(reflection_model, _Unset):
            reflection["model"] = reflection_model
        if not isinstance(reflection_minibatch_size, _Unset):
            reflection["minibatchSize"] = reflection_minibatch_size
        body: dict[str, Any] = {
            "branch": branch,
            "model": model,
            "training_file": training_file,
            "reflection": reflection,
        }
        for field, value in (
            ("sourceCommitSha", source_commit_sha),
            ("validation_file", validation_file),
            ("eval_only_dataset", eval_only_dataset),
            ("destination", destination),
        ):
            if not isinstance(value, _Unset):
                body[field] = value
        # Optional: without it the API sizes the budget to the validation split.
        if not isinstance(max_metric_calls, _Unset):
            body["budget"] = {"maxMetricCalls": max_metric_calls}
        return cast(
            InstructionOptimization,
            await self._transport.request(
                "POST",
                "/instruction-optimizations",
                json=body,
                headers=_headers(idempotency_key),
                model=InstructionOptimization,
            ),
        )

    async def list(self, model_id: str, *, limit: int = 20) -> InstructionOptimizationList:
        return cast(
            InstructionOptimizationList,
            await self._transport.request(
                "GET",
                _model_path(model_id, "/instruction-optimizations"),
                params={"limit": limit},
                model=InstructionOptimizationList,
            ),
        )

    async def get(self, instruction_optimization_id: str) -> InstructionOptimization:
        return cast(
            InstructionOptimization,
            await self._transport.request(
                "GET",
                f"/instruction-optimizations/{_segment(instruction_optimization_id)}",
                model=InstructionOptimization,
            ),
        )

    async def logs(self, instruction_optimization_id: str) -> InstructionOptimizationLogs:
        return cast(
            InstructionOptimizationLogs,
            await self._transport.request(
                "GET",
                f"/instruction-optimizations/{_segment(instruction_optimization_id)}/logs",
                model=InstructionOptimizationLogs,
            ),
        )

    async def cancel(self, instruction_optimization_id: str) -> None:
        await self._transport.request(
            "DELETE", f"/instruction-optimizations/{_segment(instruction_optimization_id)}"
        )

    async def wait(
        self,
        instruction_optimization_id: str,
        *,
        poll_interval: float = 1.0,
        timeout: float = 900.0,
        progress: bool = False,
    ) -> InstructionOptimization:
        deadline = time.monotonic() + timeout
        with JobProgress(progress) as display:
            while True:
                job = await self.get(instruction_optimization_id)
                display.update(job)
                if job.status in TERMINAL_STATUSES:
                    return job
                if time.monotonic() >= deadline:
                    raise ModaicTimeoutError(
                        "Timed out waiting for instruction optimization "
                        f"{instruction_optimization_id}."
                    )
                await asyncio.sleep(poll_interval)
