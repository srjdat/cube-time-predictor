import json
import unittest

from src.cfop import analyze, habits


def solution(algorithm):
    """Construct an inverse scramble and replay a uniformly timed algorithm.

    Args:
        algorithm: Space-separated canonical solution moves.

    Returns:
        CFOP analysis of the synthetic solve.
    """
    names = algorithm.split()
    scramble = " ".join(name if name.endswith("2") else name.rstrip("'") if name.endswith("'")
                        else name + "'" for name in reversed(names))
    moves = [{"move": name, "start": i / 10, "end": (i + 1) / 10} for i, name in enumerate(names)]
    return analyze(scramble, moves, len(names) / 10)


class CfopTests(unittest.TestCase):
    def test_stages(self):
        """Check cross, insertion, last-layer and final adjustment boundaries and habit counts.

        Args:
            None.

        Returns:
            None.
        """
        # Insert one pair, orient the yellow layer with Sune, then T-perm and AUF.
        parts = ["L", "R D R'", "R D R' D R D2 R'", "R D R' D' R' B R2 D' R' D' R D R' B'", "D2"]
        result = solution(" ".join(parts))
        self.assertEqual([stage["algorithm"] for stage in result["stages"]], parts)
        self.assertEqual(result["f2l_order"][-1], {"after_move": 4, "slots": ["RB"]})
        self.assertEqual(result["last_layer"]["edges_oriented_before_corners_after_move"], 4)
        report = habits([result, result])
        self.assertEqual(report["first_new_slots_after_cross"], {"RB": 2})
        self.assertEqual(report["stages"]["oll"]["median_move_count"], 7)
        json.dumps(report, allow_nan=False)

    def test_gaps_and_skips(self):
        """Check gap attribution, skipped stages, finish delay and empty history.

        Args:
            None.

        Returns:
            None.
        """
        moves = [{"move": "R", "start": 0.1, "end": 0.2}, {"move": "D", "start": 0.5, "end": 0.6}]
        result = analyze("D' R'", moves, 1.2)
        self.assertEqual([stage["move_count"] for stage in result["stages"]], [1, 0, 0, 0, 1])
        self.assertEqual(len(result["pauses"]), 1)
        self.assertEqual(result["pauses"][0]["stage"], "auf")
        self.assertAlmostEqual(result["finish_gap"], 0.6)
        self.assertEqual(habits([]), {"solve_count": 0})

    def test_bad_turns_and_timestamps(self):
        """Verify rejection of unsolved paths, invalid tokens and malformed timing.

        Args:
            None.

        Returns:
            None.
        """
        for move, start, end in [("R", 0, 0.1), ("R'", 0, 0), ("R'", -1, 0.2),
                                 ("R'", 0, 2), ("R'", float("nan"), 1), ("x", 0, 1)]:
            with self.subTest(move=move, start=start, end=end), self.assertRaises(ValueError):
                analyze("R", [{"move": move, "start": start, "end": end}], 1)
        with self.assertRaises(ValueError):
            analyze("R2", [{"move": "R", "start": 0, "end": 0.5},
                           {"move": "R", "start": 0.4, "end": 1}], 1)

    def test_patterns_ignore_setup(self):
        """Check that a D setup preserves the normalized OLL fingerprint.

        Args:
            None.

        Returns:
            None.
        """
        alg = "R D R' D R D2 R'"
        self.assertEqual(solution(alg)["last_layer"]["oll_pattern"],
                         solution("D " + alg)["last_layer"]["oll_pattern"])
