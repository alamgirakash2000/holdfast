"""Test sets of the benchmark protocol (configs/test_sets.toml)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass

from holdfast import paths


@dataclass(frozen=True)
class TestSet:
    """One test set: holds, stream seeds, bag split and repeats."""

    __test__ = False  # not a pytest test class
    name: str
    description: str
    holds: tuple
    seeds: tuple
    split: str
    repeats: tuple

    def loads(self):
        """List of (repeat, hold, seed) tuples, one per load of the test set."""
        return [(r, h, s) for r in self.repeats for h in self.holds for s in self.seeds]


def load_test_sets(path=None) -> dict[str, TestSet]:
    """Read every test set of a TOML config file (default configs/test_sets.toml), keyed by name."""
    with open(path or paths.TEST_SETS, "rb") as f:
        d = tomllib.load(f)
    return {
        k: TestSet(
            name=k,
            description=v.get("description", ""),
            holds=tuple(v["holds"]),
            seeds=tuple(int(s) for s in v["seeds"]),
            split=v.get("split", "train"),
            repeats=tuple(int(r) for r in v.get("repeats", [0])),
        )
        for k, v in d.items()
    }


def get(name: str) -> TestSet:
    """Return one test set of the default config by name. Raises KeyError for an unknown name."""
    sets = load_test_sets()
    if name not in sets:
        raise KeyError(f"unknown test set {name!r}, known: {', '.join(sets)}")
    return sets[name]
