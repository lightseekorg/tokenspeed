# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Importable implementation references for lightweight registration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import Any, Generic, TypeVar, cast

_T = TypeVar("_T")
_InstanceT = TypeVar("_InstanceT")


@dataclass(frozen=True)
class ImportRef(Generic[_T]):
    """Describe an implementation without importing its execution module.

    Args:
        module: Absolute Python module containing the implementation.
        qualname: Dot-separated attribute path, or None to resolve the module itself.

    Registries cache resolved implementations in their own lifecycle. The
    reference itself holds no cache, so restoring a registration or reloading
    its module cannot leave a second, hidden copy of the implementation.
    """

    module: str
    qualname: str | None = None

    def __post_init__(self) -> None:
        names = (
            (self.module,) if self.qualname is None else (self.module, self.qualname)
        )
        for name in names:
            if not name or not all(part.isidentifier() for part in name.split(".")):
                raise ValueError(f"Invalid implementation reference: {self}")

    def resolve(self) -> _T:
        """Import and return the described object, propagating import errors."""
        value = import_module(self.module)
        if self.qualname is not None:
            for name in self.qualname.split("."):
                value = getattr(value, name)
        return cast(_T, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve a construction callback and invoke it with its inputs."""
        return self.resolve()(*args, **kwargs)

    def __str__(self) -> str:
        return (
            self.module if self.qualname is None else f"{self.module}:{self.qualname}"
        )

    def construct(
        self: ImportRef[Callable[..., _InstanceT]], *args: Any, **kwargs: Any
    ) -> FactoryRef[_InstanceT]:
        """Describe construction of a stateful implementation.

        Args:
            *args: Positional inputs to the referenced factory.
            **kwargs: Named inputs to the referenced factory.

        Returns:
            A FactoryRef holding these inputs. Resolving it binds referenced
            inputs and calls the factory to construct the implementation.
        """
        return FactoryRef(self, args, tuple(kwargs.items()))


@dataclass(frozen=True)
class FactoryRef(Generic[_T]):
    """Construction inputs for an implementation owned by its registry entry.

    Args:
        factory: Importable constructor or factory.
        args: Positional construction inputs.
        kwargs: Named construction inputs, in their declared order.

    Import references among the inputs resolve before construction. No object
    is constructed while its registration is merely being declared.
    """

    factory: ImportRef[Callable[..., _T]]
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...]

    def resolve(self) -> _T:
        """Construct and return the implementation from resolved inputs."""
        return self.factory.resolve()(
            *(_resolve_argument(value) for value in self.args),
            **{key: _resolve_argument(value) for key, value in self.kwargs},
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.resolve()(*args, **kwargs)


def _resolve_argument(value: Any) -> Any:
    if isinstance(value, (ImportRef, FactoryRef)):
        return value.resolve()
    if isinstance(value, partial):
        return resolve_callable(value)
    if isinstance(value, (tuple, list)):
        items = [_resolve_argument(item) for item in value]
        if all(left is right for left, right in zip(items, value, strict=True)):
            return value
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, dict):
        items = {key: _resolve_argument(item) for key, item in value.items()}
        return (
            value if all(items[key] is item for key, item in value.items()) else items
        )
    return value


def resolve_callable(
    value: Callable | ImportRef[Callable] | FactoryRef[Callable],
) -> Callable:
    """Resolve an implementation and any callbacks bound by a partial.

    Registries call this during construction or planning and retain the real
    callable, so execution does not perform imports through a proxy.
    """
    if isinstance(value, (ImportRef, FactoryRef)):
        value = value.resolve()
    elif isinstance(value, partial):
        func = resolve_callable(value.func)
        args = tuple(_resolve_argument(arg) for arg in value.args)
        kwargs = {key: _resolve_argument(arg) for key, arg in value.keywords.items()}
        if (
            func is not value.func
            or any(a is not b for a, b in zip(args, value.args, strict=True))
            or any(kwargs[key] is not arg for key, arg in value.keywords.items())
        ):
            value = partial(func, *args, **kwargs)
    if not callable(value):
        raise TypeError(f"Implementation {value!r} is not callable")
    return value
