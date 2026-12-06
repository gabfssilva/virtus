from virtus.net import Net, Response, clip, readable
from virtus.tool import Tool, tool


def http(*, net: Net = Net(), max_chars: int = 20_000) -> Tool:
    """The `http` tool, through `net`; `max_chars` is how much of a body it returns unless the model asks for more."""

    def http(
        url: str,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: str | None = None,
        max_chars: int = max_chars,
    ) -> str:
        """Make an HTTP request. Returns the status, the main headers and the body as text: JSON reindented,
        HTML reduced to its readable text, other binary content described by type and size. Error statuses
        come back the same way, not as failures."""
        encoded = None if body is None else body.encode()
        response = net.request(url, method=method.upper(), headers=headers, body=encoded)
        names = ("content-type", "location")
        shown = (f"{name}: {response.headers[name]}" for name in names if name in response.headers)
        return "\n".join((f"HTTP {response.status}", *shown, "", clip(_body(response), max_chars)))

    return tool(http)


def _body(response: Response) -> str:
    if (text := readable(response)) is not None:
        return text
    return f"[{response.media}, {len(response.body)} bytes]"
