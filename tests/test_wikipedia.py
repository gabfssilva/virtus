import json

import pytest

from tests.test_http import Server, net
from virtus import ToolCall
from virtus.tools import Article, wikipedia

SEARCH = json.dumps({"pages": [{"id": 1, "key": "Honey_bee", "title": "Honey bee"}]}).encode()
SUMMARY = json.dumps(
    {
        "title": "Honey bee",
        "extract": "A honey bee is a eusocial flying insect.",
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Honey_bee"}},
    }
).encode()


def describe_wikipedia():
    async def it_searches_then_summarizes_each_page(monkeypatch: pytest.MonkeyPatch):
        fetch = Server((200, "application/json", SEARCH), (200, "application/json", SUMMARY))
        monkeypatch.setattr(net, "urlopen", fetch)

        result = await wikipedia().execute(ToolCall("c", "wikipedia", json.dumps({"query": "honey bee", "count": 1})))

        assert [r.full_url for r in fetch.requests] == [
            "https://en.wikipedia.org/w/rest.php/v1/search/page?q=honey+bee&limit=1",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Honey_bee",
        ]
        assert fetch.requests[0].get_header("User-agent") == net.AGENT
        assert json.loads(result.content) == [
            Article(
                title="Honey bee",
                summary="A honey bee is a eusocial flying insect.",
                url="https://en.wikipedia.org/wiki/Honey_bee",
            ).model_dump()
        ]

    async def it_uses_the_requested_edition(monkeypatch: pytest.MonkeyPatch):
        fetch = Server((200, "application/json", json.dumps({"pages": []}).encode()))
        monkeypatch.setattr(net, "urlopen", fetch)

        result = await wikipedia().execute(ToolCall("c", "wikipedia", json.dumps({"query": "abelha", "lang": "pt"})))

        assert fetch.requests[0].full_url.startswith("https://pt.wikipedia.org/w/rest.php/v1/search/page?q=abelha")
        assert result.content == "[]"
