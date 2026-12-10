"""Synchronous execution through the same Future interface as other executors."""

from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import ParamSpec, Protocol, TypeVar, runtime_checkable

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


@runtime_checkable
class Executor(Protocol):
    """Submit work, map ordered inputs, and wait for outstanding work."""

    def submit(
        self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]: ...

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]: ...

    def barrier(self) -> None: ...


class LocalExecutor:
    """Run immediately in the calling process and thread without worker resources."""

    def submit(
        self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        future: Future[R] = Future()
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            # Transport the original exception to result(), as Future requires.
            future.set_exception(exc)
        else:
            future.set_result(result)
        return future

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        return [fn(item) for item in items]

    def barrier(self) -> None:
        """All local work has already completed when submit or map returns."""
