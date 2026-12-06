import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import get_type_hints

from pydantic import BaseModel, create_model
from pydantic_core import to_json

from virtus.message import Audio, Event, File, Image, ToolCall, ToolResult, placeholder
from virtus.middleware import Capability, Method, Middleware, Next
from virtus.request import Request


@dataclass(frozen=True)
class Tool(Capability, ABC):
    """Something the model can call: its name, what it does, the JSON schema of its arguments and how it runs.

    Given as a capability, a tool is offered on every step.
    """

    name: str
    description: str

    @property
    @abstractmethod
    def schema(self) -> Mapping[str, object]: ...

    @abstractmethod
    async def execute(self, call: ToolCall) -> ToolResult:
        """Run the call; a failure comes back as an error result, so the model can react to it."""

    def middleware(self) -> tuple[Middleware, ...]:
        async def provide(request: Request, next: Next) -> AsyncIterator[Event]:
            async for event in next(replace(request, tools=(*request.tools, self))):
                yield event

        return (provide,)


@dataclass(frozen=True)
class FunctionTool(Tool, Method[Callable[..., object]]):
    """A Python function, sync or async, as a tool: `parameters` validates the arguments it is called with."""

    parameters: type[BaseModel]

    @property
    def schema(self) -> Mapping[str, object]:
        return self.parameters.model_json_schema()

    async def execute(self, call: ToolCall) -> ToolResult:
        """A returned `Image`, `Audio` or `File`, alone or in a sequence, is attached to the result and reads
        as `[image]`, `[audio]` or `[file]` in its text."""
        try:
            arguments = dict(self.parameters.model_validate_json(call.arguments or "{}"))
            return result(call, await invoke(self.function, arguments))
        except Exception as error:
            return failure(call, error)


def tool(
    function: Callable[..., object], *, name: str | None = None, description: str | None = None
) -> FunctionTool:
    """Turn a function, sync or async, into a tool described by its signature and docstring."""
    return FunctionTool(
        name=name or function.__name__,
        description=description or inspect.getdoc(function) or "",
        parameters=parameters_model(function),
        function=function,
    )


def parameters_model(function: Callable[..., object]) -> type[BaseModel]:
    """Build the arguments model from a signature, skipping a leading `self` so methods can be tools."""
    hints = get_type_hints(function, include_extras=True)
    parameters = list(inspect.signature(function).parameters.values())
    parameters = parameters[1:] if parameters and parameters[0].name == "self" else parameters

    if missing := [p.name for p in parameters if p.name not in hints]:
        raise TypeError(f"{function.__name__}: parameters need type annotations: {', '.join(missing)}")

    fields = {p.name: (hints[p.name], ... if p.default is p.empty else p.default) for p in parameters}
    # The stubs check unpacked field definitions against create_model's own `__config__`-style keywords.
    return create_model(function.__name__, **fields)  # pyrefly: ignore[no-matching-overload]


def result(call: ToolCall, value: object) -> ToolResult:
    """What a tool returned, as the result of `call`; media in it is attached."""
    images, audio, files = Image.found_in(value), Audio.found_in(value), File.found_in(value)
    match value:
        case str():
            return ToolResult(call.id, call.name, value)
        case Image() | Audio() | File():
            return ToolResult(call.id, call.name, placeholder(value) or "", images=images, audio=audio, files=files)
        case Sequence() if images or audio or files:
            text = to_json([placeholder(v) or v for v in value]).decode()
            return ToolResult(call.id, call.name, text, images=images, audio=audio, files=files)
        case _:
            return ToolResult(call.id, call.name, to_json(value).decode())


def failure(call: ToolCall, error: Exception) -> ToolResult:
    """A failed call as an error result, so the model can react to it."""
    return ToolResult(call.id, call.name, f"{type(error).__name__}: {error}", is_error=True)


async def invoke(function: Callable[..., object], arguments: Mapping[str, object]) -> object:
    """Await async callables; run sync ones in a thread so they don't block the event loop."""
    if inspect.iscoroutinefunction(function):
        return await function(**arguments)
    return await asyncio.to_thread(function, **arguments)
