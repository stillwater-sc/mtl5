#!/usr/bin/env python3
"""Tests for check_example_output.py (issue 1105): the trace comparison and the
claims, on synthetic output, so no example has to be built."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_example_output as c  # noqa: E402

SIZES = [63, 255, 1023, 4095]
SWEEP_HEAD = ("      n  3 levels: coarse      V-cycles      MG-PCG    full: levels   V-cycles    MG-PCG\n")
SWEEP_TAIL = ("With 3 fixed levels the coarse grid grows with n, and 100 sweeps stop\n")


def row(n, vfull="5", pfull="4"):
    # The example's widths: setw(7), 18, 14, 12, 16, 11, 10.
    return (f"{n:>7}{(n - 1) // 4:>18}{'not in 100':>14}{'not in 500':>12}{9:>16}"
            f"{vfull:>11}{pfull:>10}\n")


def multigrid(rows):
    sym = ("              gauss_seidel       100 GS sweeps             3.6e-03         8\n"
           "              gauss_seidel          exact (LU)             1.9e-03         8\n"
           "    symmetric_gauss_seidel       100 GS sweeps             2.5e-03         5\n"
           "    symmetric_gauss_seidel          exact (LU)             3.4e-16         5\n")
    cg = ("symmetric Gauss-Seidel (a forward and a backward sweep) is. Measured at\nn = 63, 3 levels:\n"
          "f = 1:       32 iterations, relative residual 0.00e+00\n"
          "f = x:       63 iterations, relative residual 1.42e-13\n")
    return SWEEP_HEAD + "".join(rows) + SWEEP_TAIL + sym + cg


class Multigrid(unittest.TestCase):
    def test_a_flat_converged_sweep_passes(self):
        self.assertEqual(c.multigrid_claims(multigrid([row(n) for n in SIZES]), SIZES), [])

    def test_a_full_v_cycle_that_did_not_converge_fails(self):
        out = multigrid([row(63), row(255), row(1023, vfull="not in 100"), row(4095, vfull="not in 100")])
        self.assertIn("did not converge at n = 1023, 4095", " ".join(c.multigrid_claims(out, SIZES)))

    def test_a_full_mg_pcg_that_did_not_converge_fails(self):
        # "not in 500" fills its column and touches the V-cycle count before it.
        out = multigrid([row(63), row(255), row(1023, pfull="not in 500"), row(4095, pfull="not in 500")])
        self.assertIn("5not in 500", out)
        self.assertIn("did not converge at n = 1023, 4095", " ".join(c.multigrid_claims(out, SIZES)))

    def test_a_row_that_cannot_be_read_fails(self):
        out = multigrid([row(63), row(255), "   1023   garbled\n", row(4095)])
        self.assertIn("cannot read the multigrid sweep rows", " ".join(c.multigrid_claims(out, SIZES)))

    def test_a_count_that_is_not_flat_fails(self):
        out = multigrid([row(63, vfull="5"), row(255, vfull="9"), row(1023), row(4095)])
        self.assertIn("V-cycle counts are [5, 9, 5, 5]", " ".join(c.multigrid_claims(out, SIZES)))

    def test_a_missing_size_fails(self):
        out = multigrid([row(63), row(255)])
        self.assertIn("has the sizes [63, 255]; the example sweeps [63, 255, 1023, 4095]",
                      " ".join(c.multigrid_claims(out, SIZES)))

    def test_the_sizes_come_from_the_example(self):
        self.assertEqual(c.multigrid_sizes(), SIZES)

    def test_an_mg_pcg_count_that_grows_fails(self):
        out = multigrid([row(n, pfull=str(p)) for n, p in ((63, 4), (255, 8), (1023, 16), (4095, 32))])
        self.assertIn("MG-PCG iteration counts are [4, 8, 16, 32]", " ".join(c.multigrid_claims(out, SIZES)))


class Traces(unittest.TestCase):
    def test_numbers_within_the_tolerance_match(self):
        self.assertIsNone(c.diff_json({"r": 1e-13, "x": 2.0}, {"r": 1.2e-13, "x": 2.0 * (1 + 1e-9)}))

    def test_a_bool_against_a_number_differs(self):
        self.assertIsNotNone(c.diff_json({"ok": 1}, {"ok": True}))

    def test_an_infinity_matches_only_itself(self):
        inf = float("inf")
        self.assertIsNotNone(c.diff_json(inf, 1.0))
        self.assertIsNotNone(c.diff_json(inf, -inf))
        self.assertIsNone(c.diff_json(inf, inf))

    def test_a_length_or_key_change_differs(self):
        self.assertIsNotNone(c.diff_json([1, 2], [1, 2, 3]))
        self.assertIsNotNone(c.diff_json({"a": 1}, {"b": 1}))


if __name__ == "__main__":
    unittest.main()
