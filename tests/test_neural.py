import random
import tempfile
import unittest
from pathlib import Path

from src.main import MOVE_NAMES, Solve, geometry, parse_scramble
from src.neural import predict, train, turn_rows
from src.routes import OLL, PLL, inverse, last_choices, table


def notation(moves):
    """Format move IDs for the scramble parser.

    Args:
        moves: Iterable of move IDs.

    Returns:
        Space-separated move names.
    """
    return " ".join(MOVE_NAMES[i] for i in moves)


def reviewed(sequence):
    """Build a synthetic reviewed solve using an inverse scramble and regular timing.

    Args:
        sequence: Reversible sequence of solution move IDs.

    Returns:
        Draft dictionary containing scramble, duration and timed moves.
    """
    return {
        "scramble": notation(inverse(sequence)),
        "duration": len(sequence) * 0.25,
        "moves": [{"move": MOVE_NAMES[m], "start": i * 0.25, "end": i * 0.25 + 0.2}
                  for i, m in enumerate(sequence)],
    }


class NeuralTests(unittest.TestCase):
    def setUp(self):
        """Reserve a temporary checkpoint path and register automatic cleanup.

        Args:
            None.

        Returns:
            None.
        """
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.pt"

    def check_prediction(self, scramble):
        """Assert a positive duration and verify the predicted solution by replay.

        Args:
            scramble: Scramble string for a nontrivial cube state.

        Returns:
            Prediction dictionary from the test checkpoint.
        """
        result = predict(self.path, scramble)
        self.assertGreater(result["seconds"], 0)
        turns = parse_scramble(scramble) + parse_scramble(result["solution"])
        self.assertEqual(geometry().locations(turns), list(range(54)))
        return result

    def test_history_only(self):
        """Check timing-only training, generic solutions and the already solved case.

        Args:
            None.

        Returns:
            None.
        """
        rows = [Solve("R U", 14.0, i) for i in range(10)]
        metrics = train(rows, [], self.path, 1)
        self.assertEqual(metrics["time_test_solves"], 2)
        rng = random.Random(7)
        for _ in range(12):
            result = self.check_prediction(notation(rng.choices(range(18), k=20)))
            self.assertEqual(result["reviewed_solves"], 0)
            self.assertNotIn("turn_estimates", result)
        self.assertEqual(predict(self.path, "R R'")["solution"], "")

    def test_reviewed_policy(self):
        """Verify policy timing outputs and checkpoint preservation after invalid input.

        Args:
            None.

        Returns:
            None.
        """
        samples = [reviewed(OLL[3]), reviewed(PLL[3])]
        metrics = train([], samples, self.path, 2)
        self.assertEqual(metrics["move_test_turns"], len(PLL[3]))
        result = self.check_prediction("U2 R B U D2 L2 F U R")
        self.assertEqual(len(result["turn_estimates"]), len(result["solution"].split()))
        self.assertEqual(result["reviewed_solves"], 2)
        original = self.path.read_bytes()
        samples[0]["scramble"] = "R"
        with self.assertRaises(ValueError):
            train([], samples, self.path, 1)
        self.assertEqual(original, self.path.read_bytes())

    def test_last_layer_coverage_and_reuse(self):
        """Check OLL and PLL table sizes and reuse of recorded algorithms.

        Args:
            None.

        Returns:
            None.
        """
        self.assertEqual(len(table("oll")), 216)
        self.assertEqual(len(table("pll")), 288)
        for stage, sequence in (("oll", OLL[4]), ("pll", PLL[3])):
            custom = sequence + (0, 2)
            *_, learned = turn_rows([reviewed(custom)])
            state = geometry().locations(inverse(sequence))
            expected = sequence if stage == "oll" else custom
            self.assertIn(expected, last_choices(state, stage, learned))


if __name__ == "__main__":
    unittest.main()
