"""The narrow engine interface to the dataframe library.

Everything outside `ops/` and `formats` that needs to look at a frame goes through these
functions, so the dataframe library can be swapped per op later.

Today the only backend is pandas 3 (copy-on-write, pyarrow-backed dtypes). An op declares
its backend (`Op.backend`); `ensure_backend()` is the conversion point when a second one
(polars) arrives.
"""

from dataclasses import dataclass
import functools
import os
from typing import TYPE_CHECKING, Any, Literal
lazy import concurrent.futures

lazy import numpy as np
lazy import pandas as pd
lazy import pyarrow as pa
lazy import pyarrow.compute as pc


if TYPE_CHECKING:
    from collections.abc import Sequence

type Frame = pd.DataFrame
type Backend = Literal["pandas"]


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    dtype: str


@dataclass(frozen=True, slots=True)
class FrameSummary:
    """What views need without holding a frame: shape, schema, memory."""

    n_rows: int
    columns: tuple[Column, ...]
    nbytes: int

    @property
    def n_columns(self) -> int:
        return len(self.columns)


def is_frame(obj: Any) -> bool:
    return isinstance(obj, pd.DataFrame)


def ensure_backend(frame: Frame, backend: Backend) -> Frame:
    """Convert `frame` to the frame type of `backend` (identity while pandas is the only one)."""
    if backend != "pandas":
        msg = f"Unsupported backend {backend!r}"
        raise ValueError(msg)
    return frame


def to_arrow_dtypes(frame: Frame) -> Frame:
    """Convert numpy / object columns to pyarrow-backed dtypes (no-op for arrow columns)."""
    if all(isinstance(dt, pd.ArrowDtype) for dt in frame.dtypes):
        return frame
    return frame.convert_dtypes(dtype_backend="pyarrow")


def summary(frame: Frame, buffers_: dict[int, int] | None = None) -> FrameSummary:
    """Shape, schema and size; pass `buffers(frame)` if already measured."""
    cols = tuple(Column(str(name), str(dtype)) for name, dtype in frame.dtypes.items())
    size = nbytes(frame) if buffers_ is None else int(sum(buffers_.values()))
    return FrameSummary(n_rows=len(frame), columns=cols, nbytes=size)


def window(
    frame: Frame,
    start: int,
    stop: int,
    columns: Sequence[str] | None = None,
) -> Frame:
    """Rows `start:stop` (and optionally a column subset); a view under copy-on-write."""
    part = frame.iloc[start:stop]
    return part if columns is None else part[list(columns)]


def compact(frame: Frame) -> Frame:
    """Copy a sliced frame's backing Arrow / NumPy buffers so large parent buffers can be freed."""
    if frame.shape[1] == 0 or len(frame) == 0:
        return frame.copy(deep=True)

    index = frame.index if isinstance(frame.index, pd.RangeIndex) else frame.index.copy(deep=True)
    idx: pa.Array[Any] | None = None
    cols: list[pd.Series] = []
    for i in range(frame.shape[1]):
        col = frame.iloc[:, i]
        arr = col.array
        pa_arr = getattr(arr, "_pa_array", None)
        if pa_arr is not None:
            if idx is None:
                idx = pa.array(range(len(frame)), type=pa.int64())
            taken = pa.chunked_array([pc.take(pa_arr, idx)], type=pa_arr.type)
            rebuilt = type(arr)(taken)
            cols.append(pd.Series(rebuilt, dtype=col.dtype, index=index, name=col.name))
        else:
            cols.append(col.copy(deep=True).set_axis(index))
    result = pd.concat(cols, axis=1)
    result.columns = frame.columns
    return result


PARALLEL_MIN_ROWS = 100_000
"""Row selections on frames with at least this many rows run column by column in threads."""


@functools.cache
def _row_pool() -> concurrent.futures.ThreadPoolExecutor:
    workers = min(8, os.cpu_count() or 1)
    return concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix="datacook-rows")


def _parallel(frame: Frame) -> bool:
    return len(frame) >= PARALLEL_MIN_ROWS and frame.shape[1] > 1 and (os.cpu_count() or 1) > 1


def _from_columns(frame: Frame, arrays: Sequence[Any], index: pd.Index) -> Frame:
    result = pd.DataFrame(dict(enumerate(arrays)), index=index, copy=False)
    result.columns = frame.columns
    return result.__finalize__(frame)


def take_rows(frame: Frame, indexer: Any) -> Frame:
    """`frame.take(indexer)` (row positions), large frames one column per thread.

    pandas takes column after column on one thread; Arrow's `take` releases the GIL, so
    the columns of a large frame are taken in parallel (sort: the dominant cost).
    """
    if not _parallel(frame):
        return frame.take(indexer)
    positions = np.asarray(indexer, dtype=np.intp)
    columns = [frame.iloc[:, i].array for i in range(frame.shape[1])]
    arrays = list(_row_pool().map(lambda arr: arr.take(positions), columns))
    return _from_columns(frame, arrays, frame.index.take(positions))


def mask_rows(frame: Frame, mask: Any) -> Frame | None:
    """`frame.loc[mask]` for a boolean Series on the frame's own index, else None.

    Same rules as pandas (missing values in a nullable mask count as False); large frames
    are filtered one column per thread. None: not such a mask (the caller falls back to
    pandas, which aligns / raises).
    """
    if not (
        isinstance(mask, pd.Series)
        and pd.api.types.is_bool_dtype(mask.dtype)
        and mask.index.equals(frame.index)
    ):
        return None
    if not _parallel(frame):
        return frame.loc[mask]
    keep = pd.api.indexers.check_array_indexer(frame.index, mask.array)
    columns = [frame.iloc[:, i].array for i in range(frame.shape[1])]
    arrays = list(_row_pool().map(lambda arr: arr[keep], columns))
    return _from_columns(frame, arrays, frame.index[keep])


def nbytes(frame: Frame) -> int:
    """Size of the frame's data (strings counted deep)."""
    return int(sum(buffers(frame).values()))


def _collect_arrow_buffers(arr: Any, result: dict[int, int]) -> None:
    if hasattr(arr, "chunks"):
        for chunk in arr.chunks:
            _collect_arrow_buffers(chunk, result)
        return
    for buf in arr.buffers():
        if buf is not None:
            result[buf.address] = buf.size
    dictionary = getattr(arr, "dictionary", None)
    if dictionary is not None:
        _collect_arrow_buffers(dictionary, result)
    arr_type = getattr(arr, "type", None)
    if arr_type is not None and hasattr(arr_type, "num_fields") and hasattr(arr, "field"):
        for field_idx in range(arr_type.num_fields):
            _collect_arrow_buffers(arr.field(field_idx), result)
    elif hasattr(arr, "values") and not isinstance(arr, dict):
        values = arr.values
        if hasattr(values, "buffers"):
            _collect_arrow_buffers(values, result)


def buffers(frame: Frame) -> dict[int, int]:
    """Memory buffers of a frame, `{key: nbytes}`.

    Frames that share data (copy-on-write: rename, column subset, ...) return the same keys
    for the shared buffers, so a cache can count shared memory once.
    """
    result: dict[int, int] = {}
    for i in range(frame.shape[1]):
        col = frame.iloc[:, i]
        arr = col.array
        pa_array = getattr(arr, "_pa_array", None)  # ArrowExtensionArray, ArrowStringArray
        if pa_array is not None:
            _collect_arrow_buffers(pa_array, result)
            continue
        if isinstance(arr, pd.Categorical):
            result[-(i + 1) - (id(frame) << 16)] = int(col.memory_usage(index=False, deep=True))
            continue
        np_arr = getattr(arr, "_ndarray", None)
        if np_arr is not None and np_arr.size:
            base = np_arr
            while getattr(base, "base", None) is not None and hasattr(
                base.base, "__array_interface__"
            ):
                base = base.base
            address = base.__array_interface__["data"][0]
            deep = np_arr.dtype == object
            size = int(col.memory_usage(index=False, deep=True)) if deep else base.nbytes
            result[address] = max(result.get(address, 0), size)
            continue
        # masked arrays, empty columns: no stable address, count as unshared
        result[-(i + 1) - (id(frame) << 16)] = int(col.memory_usage(index=False, deep=True))
    return result
