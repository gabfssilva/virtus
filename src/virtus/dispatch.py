"""The one tool through which an agent talks to other agents.

Every agent (or thread) given as a capability adds itself to `Request.targets` instead of becoming a tool of its
own. The calling agent's `Dispatch` turns the targets into the single `dispatch` tool at the very end of the
chain, so the model learns one tool however many agents it can reach, and middleware that rewrites tools
(`secrets()`, `lazy()`) never sees it: its arguments become another model's message. The `arguments` are those of
the addressed agent's template, which formats the message as a direct call would; the targets and their open
conversations are listed in the system prompt.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, replace
from functools import reduce
from operator import or_
from typing import TYPE_CHECKING, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from virtus.message import Audio, Event, File, Image, ToolCall, ToolResult
from virtus.middleware import Capability, Middleware, Next
from virtus.request import Request, paragraphs
from virtus.tool import Tool, failure, result

if TYPE_CHECKING:
    from virtus.agent import Agent
    from virtus.thread import Conversation

HEADER = "Agents you can `dispatch` to:"

DESCRIPTION = (
    "Send a request to one or more agents and get their replies, keyed by address. An address is an agent "
    "name for a one-off request, or `agent:conversation` to continue (or start) a named conversation with "
    "that agent, which then remembers earlier requests. `arguments` are the addressed agent's; one call "
    "sends the same arguments to every address, at once."
)

CONVERSATIONS = "Open conversations:"

ONE_OFF = re.compile(r"[0-9a-f]{32}")
"""The generated name of a one-off request's thread, kept in the caller's journal but not offered to the model."""


@dataclass(frozen=True)
class Target:
    """An agent the model can address: `conversation` gives the thread behind `name` or `name:thread`."""

    agent: Agent[..., object]
    conversation: Callable[[Conversation, str | None], Conversation]


@dataclass(frozen=True)
class Dispatch(Capability):
    """How an agent offers the agents it can reach: `header` opens their list in the system prompt, each with
    its `conversations` after it, and `description` is the `dispatch` tool's.

    Its middleware runs innermost, after the agent's capabilities have added their targets.
    """

    header: str = HEADER
    description: str = DESCRIPTION
    conversations: str = CONVERSATIONS

    def middleware(self) -> tuple[Middleware, ...]:
        async def offer(request: Request, next: Next) -> AsyncIterator[Event]:
            if request.targets:
                parent = request.thread
                lines = "\n".join(self._line(target, parent) for target in request.targets)
                tool = Dispatcher("dispatch", self.description, request.targets, parent)
                request = replace(
                    request, system=paragraphs(request.system, f"{self.header}\n{lines}"), tools=(*request.tools, tool)
                )
            async for event in next(request):
                yield event

        return (offer,)

    def _line(self, target: Target, parent: Conversation) -> str:
        name = target.agent.name
        open_threads = [t for agent, t in parent.children if agent == name and not ONE_OFF.fullmatch(t)]
        listed = f" {self.conversations} {', '.join(open_threads)}" if open_threads else ""
        return f"- {name}: {target.agent.description}{listed}"


def dispatching(target: Target) -> Middleware:
    """Middleware adding `target` to the agents the request's `dispatch` tool reaches.

    An agent with an `Image`, `Audio` or `File` parameter is refused: the model has no way to pass media.
    """
    fields = target.agent.parameters.model_fields.items()
    if media := [name for name, field in fields if _media(field.annotation)]:
        names = ", ".join(media)
        raise TypeError(f"{target.agent.name}: can't be dispatched to; the model can't fill {names} with media")

    async def add(request: Request, next: Next) -> AsyncIterator[Event]:
        async for event in next(replace(request, targets=(*request.targets, target))):
            yield event

    return add


class Arguments(BaseModel):
    model_config = ConfigDict(title="dispatch")

    to: list[str] = Field(description="Addresses: `agent` or `agent:conversation`.", min_length=1)
    arguments: dict[str, object] = Field(description="The arguments of the addressed agent.")


@dataclass(frozen=True)
class Failed:
    """What a failing address answers with, so the other addresses' replies still come back."""

    error: str

    def as_reply(self) -> dict[str, str]:
        return {"error": self.error}


@dataclass(frozen=True)
class Dispatcher(Tool):
    """The `dispatch` tool over `targets`, sending from the `parent` conversation."""

    targets: tuple[Target, ...]
    parent: Conversation

    @property
    def schema(self) -> Mapping[str, object]:
        """The parameters schema with `arguments` spelled out as one of the targets' templates."""
        union = reduce(or_, (target.agent.parameters for target in self.targets))
        arguments = TypeAdapter[object](union).json_schema()
        schema = Arguments.model_json_schema()
        defs = {**schema.get("$defs", {}), **arguments.pop("$defs", {})}
        properties = {**schema["properties"], "arguments": {**schema["properties"]["arguments"], **arguments}}
        return {**schema, "properties": properties, **({"$defs": defs} if defs else {})}

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            request = Arguments.model_validate_json(call.arguments or "{}")
            return result(call, await self._send(request.to, request.arguments))
        except Exception as error:
            return failure(call, error)

    async def _send(self, to: list[str], arguments: dict[str, object]) -> dict[str, object]:
        by_name = {target.agent.name: target for target in self.targets}
        if unknown := [address for address in to if address.partition(":")[0] not in by_name]:
            raise ValueError(f"unknown agents: {', '.join(unknown)}; known: {', '.join(by_name)}")

        async def deliver(address: str) -> object | Failed:
            """The agent's reply, or `Failed`, so one address failing doesn't lose the others' replies."""
            name, _, thread = address.partition(":")
            target = by_name[name]
            try:
                values = dict(target.agent.parameters.model_validate(arguments))
                return await target.conversation(self.parent, thread or None).send(target.agent.input(**values))
            except Exception as error:
                return Failed(f"{type(error).__name__}: {error}")

        replies = dict(zip(to, await asyncio.gather(*(deliver(address) for address in to)), strict=True))
        failed = {address: reply for address, reply in replies.items() if isinstance(reply, Failed)}
        if failed and len(failed) == len(replies):
            raise ValueError("\n".join(f"{address}: {reply.error}" for address, reply in failed.items()))
        return {address: r.as_reply() if isinstance(r, Failed) else r for address, r in replies.items()}


def _media(annotation: object) -> bool:
    return annotation in (Image, Audio, File) or any(_media(inner) for inner in get_args(annotation))
