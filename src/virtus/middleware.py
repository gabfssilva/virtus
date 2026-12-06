from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from types import MethodType
from typing import Protocol, Self, runtime_checkable

from virtus.message import Event
from virtus.request import Request

type Next = Callable[[Request], AsyncIterator[Event]]
type Middleware = Callable[[Request, Next], AsyncIterator[Event]]
"""Wraps one step of an agent run: a provider call followed by the tool calls it requested."""


@runtime_checkable
class Capability(Protocol):
    def middleware(self) -> Sequence[Middleware]: ...


@dataclass(frozen=True)
class Method[F: Callable[..., object]]:
    """A capability made from a function; read from an instance, as a method of a `Capabilities` class, the function
    is bound to it."""

    function: F

    def __get__(self, instance: object | None, owner: type | None = None) -> Self:
        return self if instance is None else replace(self, function=MethodType(self.function, instance))


def chain(middleware: Sequence[Middleware], innermost: Next) -> Next:
    """`middleware` around `innermost`, the first outermost."""

    def link(inner: Next, outer: Middleware) -> Next:
        return lambda request: outer(request, inner)

    return reduce(link, reversed(middleware), innermost)
