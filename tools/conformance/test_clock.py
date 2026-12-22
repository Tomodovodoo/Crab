"""The fast part of clock_torture.py: under a minute, on any machine.

Every request gets one legal answer, near its limit, that says why it
stopped. The bounds are wide, because a shared CI machine stalls: a case is
late only when it is late three times in a row. The strict bounds are the
quick suite's, on a quiet machine:

    python clock_torture.py --gpu --arena
"""
from __future__ import annotations

import unittest

import clock_torture


class Clock(unittest.TestCase):
    def test_fast_suite(self):
        args = clock_torture.parser().parse_args([
            "--suite", "fast", "--busy-machine", "--quiet", "--tolerance", "150", "--stop-tolerance", "1000", "--cold", "8000",
            "--judge-threads", "2", "--judge-worlds", "200",
        ])
        cases = clock_torture.suite("fast", [], gpu=False, arena=False)
        failures = clock_torture.run(args, cases)
        if any(not f.note for f in failures):
            self.fail(clock_torture.summary(failures, len(cases), 0))

    def test_moves_compare_across_notations(self):
        board = "." * 112 + "CAT" + "." * 110
        same = {clock_torture.canon(board, m) for m in ("8H.(CAT)S", "8H CATS", "8H ...S", "8H.CATS")}
        self.assertEqual(same, {((115, "S"),)})
        self.assertEqual(clock_torture.canon(board, "ex.QA"), clock_torture.canon(board, "-AQ"))
        self.assertEqual(clock_torture.canon(board, "(Pass)"), "pass")

    def test_every_bag_size_has_a_position(self):
        bags = {p.bag for n, p in clock_torture.positions().items() if n.startswith("bag")}
        # 85 cannot arise: no first play is a single tile.
        self.assertEqual(bags, set(range(87)) - {85})


if __name__ == "__main__":
    unittest.main()
