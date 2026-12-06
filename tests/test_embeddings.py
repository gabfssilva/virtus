import json

import httpx2
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage

from virtus.providers import Embeddings


def describe_embeddings():
    async def it_returns_one_vector_per_text_in_input_order():
        client = Replaying(
            [
                Embedding(embedding=[0.0, 1.0], index=1, object="embedding"),
                Embedding(embedding=[1.0, 0.0], index=0, object="embedding"),
            ]
        )
        provider = Embeddings("text-embedding-3-small", api_key="k", http_client=client.http, dimensions=2)

        assert await provider.embed(("a", "b"), "document") == [[1.0, 0.0], [0.0, 1.0]]
        assert client.calls == [
            {"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 2, "encoding_format": "base64"}
        ]

    async def it_sends_the_kind_as_voyage_input_type_when_asked_and_skips_empty_input():
        client = Replaying([Embedding(embedding=[1.0], index=0, object="embedding")])
        provider = Embeddings(
            "voyage-4", api_key="k", base_url="https://ai.mongodb.com/v1", http_client=client.http, input_type=True
        )

        assert await provider.embed([], "query") == []
        assert await provider.embed(["q"], "query") == [[1.0]]
        assert client.calls == [
            {"model": "voyage-4", "input": ["q"], "encoding_format": "base64", "input_type": "query"}
        ]


class Replaying:
    """An embeddings server behind `httpx2.MockTransport`: records the JSON body of each request and answers with
    the given items."""

    def __init__(self, data: list[Embedding]) -> None:
        self.data = data
        self.calls: list[dict[str, object]] = []
        self.http = httpx2.AsyncClient(transport=httpx2.MockTransport(self.answer))

    def answer(self, request: httpx2.Request) -> httpx2.Response:
        self.calls.append(json.loads(request.content))
        usage = Usage(prompt_tokens=1, total_tokens=1)
        body = CreateEmbeddingResponse(data=self.data, model="test", object="list", usage=usage).model_dump_json()
        return httpx2.Response(200, headers={"content-type": "application/json"}, text=body)
