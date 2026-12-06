from dataclasses import dataclass

import httpx2
from openai import AsyncOpenAI


@dataclass(frozen=True)
class Connection:
    """How `ChatCompletions`, `Responses` and `Embeddings` reach their server; each builds its client from it on
    first use, so building an agent doesn't require credentials."""

    api_key: str | None
    base_url: str | None
    timeout: float
    max_retries: int
    http_client: httpx2.AsyncClient | None

    def openai(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
            http_client=self.http_client,
        )
