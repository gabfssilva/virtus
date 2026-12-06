"""HTTP for the ready-made tools and `knowledge()`: stdlib only, a timeout, a descriptive user agent, a retry when
rate limited."""

import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import HTTPError
from urllib.request import Request, urlopen

AGENT = "virtus (https://github.com/gabfssilva/virtus)"
RETRIED = frozenset({"GET", "HEAD", "OPTIONS"})


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]
    """Header names in lower case."""
    body: bytes

    @property
    def media(self) -> str:
        """The content type without its parameters, in lower case; empty when the server declared none."""
        return self.headers.get("content-type", "").partition(";")[0].strip().lower()

    @property
    def text(self) -> str:
        """The body decoded by the charset the content type names, UTF-8 when it names none."""
        _, *params = (part.strip() for part in self.headers.get("content-type", "").split(";"))
        charset = next((p.removeprefix("charset=") for p in params if p.startswith("charset=")), "utf-8")
        return self.body.decode(charset, errors="replace")


@dataclass(frozen=True)
class Net:
    """How virtus reaches the network: `timeout` in seconds, `retries` after a 429 or a timeout, each after
    `pause` seconds (arXiv wants three between requests), and the `agent` sent as the user agent. Only the
    `retried` methods, those without side effects, are ever sent twice."""

    agent: str = AGENT
    timeout: float = 20
    retries: int = 1
    pause: float = 3
    retried: frozenset[str] = RETRIED

    def __post_init__(self) -> None:
        if self.retries < 0:
            raise ValueError(f"retries must be at least 0, got {self.retries}")

    def request(
        self, url: str, *, method: str = "GET", headers: Mapping[str, str] | None = None, body: bytes | None = None
    ) -> Response:
        """Any status is a response, not an error."""
        try:
            return self._open(url, method, headers, body)
        except HTTPError as error:
            return Response(error.code, _lower(error.headers.items()), error.read())

    def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> bytes:
        """A successful body; an error status raises `HTTPError`."""
        return self._open(url, "GET", headers, None).body

    def _open(self, url: str, method: str, headers: Mapping[str, str] | None, body: bytes | None) -> Response:
        prepared = Request(url, data=body, headers={"User-Agent": self.agent, **(headers or {})}, method=method)

        def attempt() -> Response:
            with urlopen(prepared, timeout=self.timeout) as response:
                return Response(response.status, _lower(response.headers.items()), response.read())

        for _ in range(self.retries if method in self.retried else 0):
            try:
                return attempt()
            except HTTPError as error:
                if error.code != 429:
                    raise
            except TimeoutError:
                pass
            time.sleep(self.pause)
        return attempt()


def clip(text: str, max_chars: int) -> str:
    """The text cut to `max_chars`, saying so and how long it was."""
    return text if len(text) <= max_chars else f"{text[:max_chars]}\n… [truncated; {len(text)} chars in total]"


def readable(response: Response) -> str | None:
    """The body as text by its content type: JSON reindented, HTML reduced to its readable text; `None` when
    it is binary."""
    media = response.media
    if "json" in media:
        try:
            return json.dumps(json.loads(response.body), indent=1, ensure_ascii=False)
        except ValueError:
            return response.text
    if media == "text/html" or media == "application/xhtml+xml":
        return _Text.of(response.text)
    if media.startswith("text/") or media in {"application/xml", "application/javascript"} or not media:
        return response.text
    return None


class _Text(HTMLParser):
    """The readable text of a page: block elements become line breaks, scripts and styles vanish."""

    SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head"})
    BLOCK = frozenset(
        {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "header"}
        | {"footer", "nav", "ul", "ol", "table", "pre", "blockquote", "hr"}
    )

    @classmethod
    def of(cls, html: str) -> str:
        parser = cls()
        parser.feed(html)
        lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.hidden += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _lower(items: list[tuple[str, str]]) -> Mapping[str, str]:
    return {name.lower(): value for name, value in items}
