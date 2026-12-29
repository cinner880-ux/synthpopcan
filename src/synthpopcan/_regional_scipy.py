"""The part of optional SciPy used by regional fitting.

SciPy's untyped module interfaces are accessed only here. Keep array-valued
bounds, sparse matrix operations and missing solver results explicit for
type checking. Resolve modules at call time so base installations stay usable.
"""

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Protocol, TypedDict, Unpack, cast

import numpy as np


class Constraint(Protocol):
    def residual(self, x: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]: ...


class Bounds(Protocol):
    lb: np.ndarray
    ub: np.ndarray


class SolverResult(Protocol):
    status: int
    success: bool
    message: str
    x: np.ndarray | None
    fun: float | None


class SolverInputs(TypedDict, total=False):
    integrality: int | np.ndarray
    bounds: Bounds
    constraints: Constraint | Sequence[Constraint]


class SparseMatrix(Protocol):
    def __neg__(self) -> "SparseMatrix": ...
    def __matmul__(self, vector: np.ndarray, /) -> np.ndarray: ...


_Matrix = np.ndarray | SparseMatrix
_Limit = float | Sequence[float] | np.ndarray
_Shape = tuple[int, int]
_Coordinates = tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]


class _Sparse(Protocol):
    def csc_matrix(
        self,
        data: np.ndarray | _Shape | _Coordinates,
        /,
        *,
        shape: _Shape | None = None,
    ) -> SparseMatrix: ...

    def hstack(
        self, blocks: Sequence[_Matrix], /, *, format: str | None = None
    ) -> SparseMatrix: ...

    def eye(self, size: int, /) -> SparseMatrix: ...


class _Optimize(Protocol):
    Bounds: Callable[[_Limit, _Limit], Bounds]
    LinearConstraint: Callable[[_Matrix, _Limit, _Limit], Constraint]

    def milp(
        self,
        cost: np.ndarray,
        /,
        *,
        options: dict[str, float],
        **inputs: Unpack[SolverInputs],
    ) -> SolverResult: ...


def optimize() -> _Optimize:
    return cast(_Optimize, import_module("scipy.optimize"))


def sparse() -> _Sparse:
    return cast(_Sparse, import_module("scipy.sparse"))
