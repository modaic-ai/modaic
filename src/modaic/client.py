from __future__ import annotations

import httpx

from ._deployments import AsyncDeployments, Deployments
from ._fine_tuning import AsyncFineTunes, FineTunes
from ._protege import AsyncProtege, Protege
from ._resources import (
    AsyncBatchDecisions,
    AsyncDecisions,
    AsyncExamples,
    AsyncIdentity,
    AsyncInstructionOptimizations,
    AsyncModels,
    BatchDecisions,
    Decisions,
    Examples,
    Identity,
    InstructionOptimizations,
    Models,
)
from ._transport import AsyncTransport, SyncTransport
from ._workspace_resources import AsyncResources, AsyncUploads, Resources, Uploads


class Modaic:
    """Synchronous Modaic API client."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._transport = SyncTransport(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            client=http_client,
        )
        self.predictions = Decisions(self._transport)
        self.decisions = self.predictions
        self.identity = Identity(self._transport)
        self.models = Models(self._transport)
        self.examples = Examples(self._transport)
        self.batch_predictions = BatchDecisions(self._transport)
        self.batch_decisions = self.batch_predictions
        self.instruction_optimizations = InstructionOptimizations(self._transport)
        self.fine_tunes = FineTunes(self._transport)
        self.uploads = Uploads(self._transport)
        self.resources = Resources(self._transport)
        self.protege = Protege(self._transport)
        self.deployments = Deployments(self._transport)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> Modaic:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncModaic:
    """Asynchronous Modaic API client."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._transport = AsyncTransport(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            client=http_client,
        )
        self.predictions = AsyncDecisions(self._transport)
        self.decisions = self.predictions
        self.identity = AsyncIdentity(self._transport)
        self.models = AsyncModels(self._transport)
        self.examples = AsyncExamples(self._transport)
        self.batch_predictions = AsyncBatchDecisions(self._transport)
        self.batch_decisions = self.batch_predictions
        self.instruction_optimizations = AsyncInstructionOptimizations(self._transport)
        self.fine_tunes = AsyncFineTunes(self._transport)
        self.uploads = AsyncUploads(self._transport)
        self.resources = AsyncResources(self._transport)
        self.protege = AsyncProtege(self._transport)
        self.deployments = AsyncDeployments(self._transport)

    async def close(self) -> None:
        await self._transport.close()

    async def __aenter__(self) -> AsyncModaic:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


ModaicClient = Modaic
AsyncModaicClient = AsyncModaic
