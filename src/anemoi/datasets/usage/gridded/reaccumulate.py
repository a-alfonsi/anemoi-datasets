# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy
import datetime
import logging
from functools import cached_property
from typing import Any

import numpy as np
from anemoi.utils.dates import frequency_to_string
from anemoi.utils.dates import frequency_to_timedelta
from numpy.typing import NDArray

from anemoi.datasets import MissingDateError
from anemoi.datasets.usage.dataset import Dataset
from anemoi.datasets.usage.dataset import FullIndex
from anemoi.datasets.usage.debug import Node
from anemoi.datasets.usage.debug import Source
from anemoi.datasets.usage.debug import debug_indexing
from anemoi.datasets.usage.forwards import Forwards
from anemoi.datasets.usage.gridded.indexing import expand_list_indexing

LOG = logging.getLogger(__name__)


def _as_timedelta(value: str | int | float | datetime.timedelta) -> datetime.timedelta:
    if isinstance(value, datetime.timedelta):
        return value
    return frequency_to_timedelta(value)


def _ratio(numerator: datetime.timedelta, denominator: datetime.timedelta, label: str) -> int:
    num = int(numerator.total_seconds())
    den = int(denominator.total_seconds())
    if den <= 0:
        raise ValueError(f"{label}: denominator must be positive, got {denominator}")
    if num % den:
        raise ValueError(f"{label}: {numerator} is not a multiple of {denominator}")
    return num // den


def accumulation_variables(dataset: Dataset) -> list[str]:
    """Return variables marked as accumulations in dataset metadata."""
    return [v for v, typed in dataset.typed_variables.items() if typed.is_accumulation]


class Reaccumulate(Forwards):
    """Change the accumulation period of selected variables in a regular gridded dataset."""

    def __init__(self, dataset: Dataset, config: str | int | datetime.timedelta | dict[str, Any]) -> None:
        super().__init__(dataset)

        if isinstance(config, dict):
            period = config.get("period")
            variables = config.get("variables", "auto")
            missing = config.get("missing", "error")
        else:
            period = config
            variables = "auto"
            missing = "error"

        if period is None:
            raise ValueError("reaccumulate requires a 'period'")
        if missing not in ("error", "skip"):
            raise ValueError(f"reaccumulate missing must be 'error' or 'skip', got {missing!r}")

        self.period = _as_timedelta(period)
        self.missing_policy = missing

        if variables == "auto":
            variables = accumulation_variables(dataset)
        elif isinstance(variables, str):
            variables = [variables]
        else:
            variables = list(variables)

        if not variables:
            raise ValueError("No accumulated variables found for reaccumulate")

        unknown = [v for v in variables if v not in dataset.variables]
        if unknown:
            raise ValueError(f"Unknown variables in reaccumulate: {unknown}")

        typed = dataset.typed_variables
        not_accumulated = [v for v in variables if not typed[v].is_accumulation]
        if not_accumulated:
            raise ValueError(f"Variables are not marked as accumulations: {not_accumulated}")

        native_periods = {typed[v].period for v in variables}
        if None in native_periods:
            missing_period = [v for v in variables if typed[v].period is None]
            raise ValueError(f"Variables have no accumulation period metadata: {missing_period}")
        if len(native_periods) != 1:
            raise ValueError(f"All reaccumulated variables must have the same native period, got {native_periods}")

        self.native_period = native_periods.pop()
        assert self.native_period is not None

        if self.native_period != dataset.frequency:
            raise NotImplementedError(
                "reaccumulate currently requires the native accumulation period "
                f"({self.native_period}) to match the dataset frequency ({dataset.frequency})"
            )

        self.n = _ratio(self.period, self.native_period, "reaccumulate period")
        self.step = _ratio(self.period, dataset.frequency, "reaccumulate frequency")
        if self.n < 1:
            raise ValueError(f"reaccumulate period must be >= native period, got {self.period} < {self.native_period}")

        self._variables = variables
        self.indices = [dataset.name_to_index[v] for v in self._variables]
        self._source_indices = self._compute_source_indices()
        if not self._source_indices:
            raise ValueError(
                f"No complete {frequency_to_string(self.period)} accumulation windows are available "
                f"in dataset with {len(dataset)} dates"
            )

    def _compute_source_indices(self) -> list[int]:
        result = []
        for i in range(0, len(self.forward), self.step):
            if i - self.n + 1 < 0:
                if self.missing_policy == "error":
                    continue
                continue
            result.append(i)
        return result

    @property
    def frequency(self) -> datetime.timedelta:
        return self.period

    @property
    def start_date(self):
        return self.dates[0]

    @property
    def end_date(self):
        return self.dates[-1]

    @cached_property
    def dates(self) -> NDArray[np.datetime64]:
        return self.forward.dates[self._source_indices]

    def __len__(self) -> int:
        return len(self._source_indices)

    @property
    def variables(self) -> list[str]:
        return self._variables

    @cached_property
    def name_to_index(self) -> dict[str, int]:
        return {k: i for i, k in enumerate(self.variables)}

    @cached_property
    def variables_metadata(self) -> dict[str, Any]:
        result = {k: copy.deepcopy(self.forward.variables_metadata.get(k, {})) for k in self.variables}
        period = frequency_to_string(self.period)
        for metadata in result.values():
            metadata["process"] = "accumulation"
            metadata["period"] = ("0h", period)
        return result

    @property
    def shape(self):
        shape = list(self.forward.shape)
        shape[0] = len(self)
        shape[1] = len(self.indices)
        return tuple(shape)

    @cached_property
    def statistics(self) -> dict[str, NDArray[Any]]:
        return {k: v[self.indices] for k, v in self.forward.statistics.items()}

    def statistics_tendencies(self, delta: datetime.timedelta | None = None) -> dict[str, NDArray[Any]]:
        if delta is None:
            delta = self.frequency
        return {k: v[self.indices] for k, v in self.forward.statistics_tendencies(delta).items()}

    def _raise_if_missing_in_window(self, output_index: int, forward_missing: set[int]) -> None:
        end = self._source_indices[output_index]
        for j in range(end - self.n + 1, end + 1):
            if j in forward_missing:
                raise MissingDateError(
                    f"Reaccumulation window for date {self.forward.dates[end]} "
                    f"overlaps with missing forward index {j} (date {self.forward.dates[j]})"
                )

    def _variable_index(self, selector):
        if selector is None:
            return self.indices
        if isinstance(selector, int):
            if selector < 0:
                selector = len(self.indices) + selector
            return self.indices[selector]
        if isinstance(selector, slice):
            return self.indices[selector]
        if isinstance(selector, (list, tuple)):
            result = []
            for i in selector:
                if i < 0:
                    i = len(self.indices) + i
                result.append(self.indices[i])
            return result
        raise TypeError(f"Unsupported variable index type {type(selector).__name__}")

    def _sum_one(self, i: int, rest: tuple[Any, ...]) -> NDArray[Any]:
        if i < 0:
            i = len(self) + i
        if i >= len(self):
            raise IndexError(f"Index out of range: {i}")

        forward_missing = self.forward.missing
        if forward_missing:
            self._raise_if_missing_in_window(i, forward_missing)

        selector = rest[0] if rest else None
        variable_index = self._variable_index(selector)
        remaining = rest[1:] if rest else ()
        end = self._source_indices[i]
        window = slice(end - self.n + 1, end + 1)
        return np.sum(self.forward[(window, variable_index) + remaining], axis=0)

    @debug_indexing
    @expand_list_indexing
    def __getitem__(self, n: FullIndex) -> NDArray[Any]:
        if isinstance(n, slice):
            n = (n,)

        if isinstance(n, tuple):
            first = n[0]
            rest = n[1:]

            if isinstance(first, int):
                return self._sum_one(first, rest)

            if isinstance(first, slice):
                first = list(range(*first.indices(len(self))))

            if isinstance(first, (list, tuple)):
                return np.array([self._sum_one(i, rest) for i in first])

            raise TypeError(f"Expected int, slice, list or tuple as first element, got {type(first)}")

        if isinstance(n, int):
            return self._sum_one(n, ())

        raise TypeError(f"Expected int, slice, tuple, got {type(n)}")

    @cached_property
    def missing(self) -> set[int]:
        result = set()
        forward_missing = self.forward.missing
        if not forward_missing:
            return result

        for output_index, end in enumerate(self._source_indices):
            for j in range(end - self.n + 1, end + 1):
                if j in forward_missing:
                    result.add(output_index)
                    break
        return result

    def source(self, index: int) -> Source:
        return Source(self, index, self.forward.source(self.indices[index]))

    def tree(self) -> Node:
        return Node(
            self,
            [self.forward.tree()],
            reaccumulate={"period": frequency_to_string(self.period), "variables": self.variables},
        )

    def forwards_subclass_metadata_specific(self) -> dict[str, Any]:
        return {"reaccumulate": {"period": frequency_to_string(self.period), "variables": self.variables}}
