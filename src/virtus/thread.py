from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Hashable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import reduce
from itertools import count
from operator import add
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable
from uuid import uuid4
from weakref import WeakValueDictionary

from virtus.dispatch import Target, dispatching
from virtus.journal import Journal, MemoryJournal
from virtus.live import Live
from virtus.message import (
    AssistantMessage,
    AudioDelta,
    Event,
    Message,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolResult,
    Usage,
    UserMessage,
)
from virtus.middleware import Capability, Middleware, chain
from virtus.provider import LiveProvider, Session
from virtus.request import Modality, Request

if TYPE_CHECKING:
    from virtus.agent import Agent


@runtime_checkable
class Conversation(Protocol):
    """What middleware and parent threads see of a thread, independent of its agent's types."""

    id: str
    """The thread's name within its agent: what `agent.thread(id)` takes. `path` is the unique key."""

    @property
    def path(self) -> tuple[str, ...]:
        """`(agent name, id)` for a root thread; delegation appends (agent name, thread name) to the parent's path."""
        ...

    @property
    def history(self) -> tuple[Message, ...]: ...

    @property
    def children(self) -> Sequence[tuple[str, str]]:
        """(agent name, thread name) of the threads opened by delegation from this one."""
        ...

    def dispose(self) -> None: ...

    async def send(self, message: UserMessage) -> object:
        """Run one turn from an already formatted user message and return the complete answer."""
        ...

    def child(self, key: tuple[str, str], agent: Agent[..., object]) -> Conversation:
        """The thread under `key`, served by `agent`, in the same journal."""
        ...


class Thread[**P, R](Capability, Conversation):
    """A conversation with an agent, kept across calls.

    A thread is a handle: its state is the history in the journal, read before each run and written after
    each completed step. The history holds what the provider actually received, after middleware such as
    redaction or compaction, plus the replies, so those rewrites carry over to later turns; a turn rejected
    by a middleware leaves it unchanged. Handles to the same conversation in one process run one at a time.

    Without a journal of its own the thread gets a private `MemoryJournal`, which is what a direct one-off
    call of an agent uses: nothing of its reaches the agent's journal.

    Used as a capability, every message dispatched to its agent, from any caller, lands in this one thread.
    """

    def __init__(self, agent: Agent[P, R], path: tuple[str, ...] | None = None, journal: Journal | None = None):
        self.agent: Final[Agent[P, R]] = agent
        self._path = path or (agent.name, uuid4().hex)
        self.id = self._path[-1]
        self._journal = journal or MemoryJournal()
        self._lock = _lock(self._journal.key(self._path))

    @property
    def path(self) -> tuple[str, ...]:
        return self._path

    @property
    def history(self) -> tuple[Message, ...]:
        return tuple(self._journal.read(self._path) or ())

    @property
    def children(self) -> Sequence[tuple[str, str]]:
        return self._journal.children(self._path)

    @property
    def usage(self) -> Usage:
        """The tokens every provider call in this conversation consumed, as far as the provider reported them."""
        return reduce(add, (m.usage for m in self.history if isinstance(m, AssistantMessage) and m.usage), Usage())

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.agent.output.consume(self._stream(self.agent.input(*args, **kwargs)))

    def resume(self) -> R:
        """Finish a run that was interrupted, or return the last answer again if none was.

        A history ending in tool results continues from the next provider call; one ending in an
        answer replays that answer without calling anything. An empty thread has nothing to resume.
        """
        return self.agent.output.consume(self._stream(None))

    def dispose(self) -> None:
        """Delete the conversation and the threads opened from it from the journal."""
        self._journal.delete(self._path)

    @asynccontextmanager
    async def live(self) -> AsyncIterator[Live]:
        """Talk to this thread over the provider's realtime connection; see `Live`."""
        provider = self.agent.provider
        if not isinstance(provider, LiveProvider):
            raise TypeError(f"{provider!r} has no realtime connection")
        async with provider.connect() as session:
            spoken = _Answering.spoken(session)
            yield Live(session, lambda message: self._stream(message, spoken))

    def middleware(self) -> tuple[Middleware, ...]:
        return (dispatching(Target(self.agent, lambda parent, thread: self)),)

    async def send(self, message: UserMessage) -> object:
        return await self.agent.output.final(self._stream(message))

    def child(self, key: tuple[str, str], agent: Agent[..., object]) -> Conversation:
        return Thread(agent, (*self._path, *key), self._journal)

    async def _stream(
        self, message: UserMessage | None, answering: _Answering | None = None
    ) -> AsyncGenerator[Event, None]:
        async with self._lock:
            async for event in self._run(message, answering or _Answering.written(self.agent.output.media)):
                yield event

    async def _run(self, message: UserMessage | None, answering: _Answering) -> AsyncIterator[Event]:
        """Repeat steps until one ends without tool calls, updating the history after each step.

        Without a message, the run resumes from the history: nothing is called if it already ends in
        an answer, which is replayed instead.
        """
        agent = self.agent
        pending = [*self.history, message] if message else [*self.history]

        match pending:
            case []:
                raise RuntimeError(f"{agent.name}: thread {self.id!r} has nothing to resume")
            case [*_, AssistantMessage(content=content, tool_calls=()) as answer] if message is None:
                yield TextDelta(content)
                yield answer
                return

        async def step(request: Request) -> AsyncIterator[Event]:
            """One reply, then the tool calls it asked for, run in parallel."""
            tools = (*request.tools, *request.deferred)
            known = {t.name: t for t in tools}
            if len(known) < len(tools):
                names = [t.name for t in tools]
                repeated = sorted({name for name in names if names.count(name) > 1})
                raise ValueError(f"{agent.name}: more than one tool named {', '.join(repeated)}")

            async def execute(call: ToolCall) -> ToolResult:
                if found := known.get(call.name):
                    return await found.execute(call)
                return ToolResult(call.id, call.name, f"Unknown tool: {call.name}", is_error=True)

            reply: AssistantMessage | None = None
            async for event in answering.respond(request):
                if isinstance(event, AssistantMessage):
                    reply = event
                yield event

            if reply is None:
                raise RuntimeError(f"{request.provider!r} finished without an assistant message")

            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(execute(call)) for call in reply.tool_calls]

            for task in tasks:
                await answering.deliver(task.result())
                yield task.result()

        for iteration in count():
            sent: Request | None = None

            async def terminal(request: Request) -> AsyncIterator[Event]:
                """Record what the middleware let through: that, not the request it started from, is the history."""
                nonlocal sent
                sent = request
                async for event in step(request):
                    yield event

            produced: list[Message] = []
            request = Request(
                system=agent.system,
                messages=tuple(pending),
                tools=(),
                output=agent.output.schema,
                media=answering.media,
                iteration=iteration,
                provider=agent.provider,
                thread=self,
            )

            async for event in chain(agent.chain, terminal)(request):
                if not isinstance(event, (TextDelta, AudioDelta, ToolCallDelta)):
                    produced.append(event)
                yield event

            pending = [*(sent.messages if sent else pending), *produced]
            self._journal.write(self._path, pending)

            match produced:
                case [*_, ToolResult()]:
                    continue
                case _:
                    return


@dataclass(frozen=True)
class _Answering:
    """What answers each step of a run: the request's provider, or a live session, which also takes the tool
    results back and always answers aloud."""

    media: tuple[Modality, ...]
    respond: Callable[[Request], AsyncIterator[Event]]
    deliver: Callable[[ToolResult], Awaitable[None]]

    @classmethod
    def written(cls, media: tuple[Modality, ...]) -> _Answering:
        async def keep(result: ToolResult) -> None:
            pass

        return cls(media, lambda request: request.provider.complete(request), keep)

    @classmethod
    def spoken(cls, session: Session) -> _Answering:
        def respond(request: Request) -> AsyncIterator[Event]:
            return session.respond(request.system, (*request.tools, *request.loaded))

        return cls(("audio",), respond, session.deliver)


_locks: WeakValueDictionary[Hashable, asyncio.Lock] = WeakValueDictionary()


def _lock(key: Hashable) -> asyncio.Lock:
    """One lock per stored conversation, shared by every handle to it and dropped with the last one."""
    if found := _locks.get(key):
        return found
    lock = _locks[key] = asyncio.Lock()
    return lock
