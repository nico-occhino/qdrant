"""Tests for t43_mpg_used.py: the frozen budget table, the census arithmetic and the row gates."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t43_mpg_used as M  # noqa: E402


def test_frozen_budget_table():
    e1, best = 3_344_565_562, 3_344_696_634
    assert [M.budget(e1, f) for f in (0.5, 0.25)] == [2_096_103_424, 1_259_339_776]
    assert [M.budget(best, f) // M.MIB for f in (0.5, 0.25)] == [1999, 1201]
    assert [M.budget(5_684_077_882, f) // M.MIB for f in (1.0, 0.5, 0.25)] == [5825, 3114, 1759]
    assert M.budget(M.MIB * 4 - M.B % M.MIB, 1) == (M.B // M.MIB + 4) * M.MIB          # an exact MiB is not rounded up


def test_used_bytes():
    c = {"block_bytes": 8192, "generation": 201, "pending_retired_pages": 0, "reusable_pages": 85034,
         "unclassified_unreachable_pages": 200551}
    assert M.used_bytes(5_684_077_882, c) == 3_344_565_562
    with pytest.raises(ValueError):
        M.used_bytes(1, {**c, "pending_retired_pages": 1})


def test_every_pass_needs_every_query_once():
    rows = [{"arm": "e1", "knob": 1, "pass": p, "query": q} for p in (1, 2, 3) for q in range(1000)]
    assert len(M.by_pass(rows, "e1", 1)[3]) == 1000
    for bad in (rows[1:], rows + rows[:1], [{**rows[0], "knob": 2}] + rows[1:]):
        with pytest.raises(ValueError):
            M.by_pass(bad, "e1", 1)
