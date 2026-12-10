"""Synchronous execution through the same Future interface as other executors."""

from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import ParamSpec, Protocol, TypeVar, runtime_checkable

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


__all__ = [
    "Executor",
    "LocalExecutor",
]


@runtime_checkable
class Executor(Protocol):
    """Structural execution contract with ordered mapping and explicit completion.

    Implementations declare methods only; no protocol defaults impose attributes
    on duck-typed executors. Submission failures are delivered through Future.result().
    """

    def submit(
        self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        """Submit a callable and return its result/exception Future."""
        ...

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        """Return ordered results, propagating callable exceptions."""
        ...

    def barrier(self) -> None:
        """Wait for outstanding work to finish before returning."""
        ...


class LocalExecutor:
    """Execute synchronously in the caller's process/thread without worker resources.

    submit captures exceptions in an already-completed Future; map executes eagerly
    in input order and propagates exceptions directly. No background work remains.
    """

    def submit(
        self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        """Run fn immediately and return a completed Future.

        Returns:
            A Future whose result() returns the value or re-raises the original
            exception, including BaseException subclasses. Nothing runs in a worker.
        """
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
        """Apply fn eagerly in input order and return ordered results.

        Callable exceptions propagate directly; items after the failing item are not
        processed. This method does not wrap failures in Futures.
        """
        return [fn(item) for item in items]

    def barrier(self) -> None:
        """Return immediately because all submitted local work is already complete."""
