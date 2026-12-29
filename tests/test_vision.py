import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from src import vision
from src.main import geometry, parse_scramble


class VisionTest(unittest.TestCase):
    def setUp(self):
        """Create a temporary calibrated video with known moves, a pause and a pose change.

        Args:
            None.

        Returns:
            None.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.video = Path(directory.name) / "solve.avi"
        self.calibration = self.video.with_suffix(".json")
        self.scramble = "R U F2 L B D"
        self.solution = "D' B' L' F2 U' R'".split()
        palette = [[245, 245, 245], [10, 10, 210], [25, 190, 10],
                   [10, 240, 240], [10, 130, 250], [215, 30, 20]]
        corners = [[[x, 10], [x+90, 10], [x+90, 100], [x, 100]] for x in (10, 110, 210)]
        config = {"size": [320, 120], "corners": corners, "palette": palette}
        self.calibration.write_text(json.dumps(config))
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 120))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(len(self.solution)+1):
                pose = (0, 2, 1) if i < 4 else (3, 2, 4)
                state = geometry().locations(parse_scramble(self.scramble + " " + " ".join(self.solution[:i])))
                colors = np.argsort(state)[vision._poses()[pose]] // 9
                frame = np.zeros((120, 320, 3), np.uint8)
                for (x, y), color in zip(vision._grid(corners), colors):
                    frame[y-13:y+13, x-13:x+13] = palette[color]
                for _ in range(15 if i == 2 else 4):
                    writer.write(frame)
        finally:
            writer.release()

    def test_webcam_time_base(self):
        """Simulate irregular camera reads and check the encoded clip duration.

        Args:
            None.

        Returns:
            None.
        """
        from src import capture

        output = self.video.with_name("capture.mp4")
        with patch.object(capture.cv2, "VideoCapture") as camera, \
                patch.object(capture, "show", side_effect=[32, 255, 32]), \
                patch.object(capture.time, "monotonic", side_effect=[0, 0, .1, .2]):
            camera.return_value.read.return_value = (True, np.zeros((120, 320, 3), np.uint8))
            duration = capture.record(output, self.scramble, 0)
            camera.return_value.release.assert_called_once()
        self.assertAlmostEqual(duration, 13 / 60)
        self.assertAlmostEqual(vision.analyze(output, self.scramble)["duration"], duration)

    def test_turns_and_motion(self):
        """Compare decoded turns, orientations, pause and duration with the fixture.

        Args:
            None.

        Returns:
            None.
        """
        result = vision.analyze(self.video, self.scramble, self.calibration)
        self.assertEqual([m["move"] for m in result["moves"]], self.solution)
        self.assertTrue(result["diagnostics"]["replay_solved"])
        self.assertEqual(len(result["diagnostics"]["orientations"]), 2)
        self.assertEqual(len(result["pauses"]), 1)
        self.assertAlmostEqual(result["pauses"][0]["start"], .3)
        self.assertAlmostEqual(result["duration"], 39/30)
        json.dumps(result)

    def test_recording_to_personal_prediction(self):
        """Exercise import, review validation, training, solved prediction and stale draft detection.

        Args:
            None.

        Returns:
            None.
        """
        from src import pipeline
        from src.main import MOVE_IDS

        library = self.video.parent / "library"
        model = self.video.parent / "test.pt"

        def run(*args):
            """Run a command using the temporary test library.

            Args:
                *args: Command name and options converted to strings for parsing.

            Returns:
                Pipeline result dictionary for the requested command.
            """
            parsed = pipeline.parser().parse_args(["--library", str(library), *map(str, args)])
            return pipeline.run(parsed)

        folder = Path(run("import", self.video, "--scramble", self.scramble)["folder"])
        self.assertEqual(run("habits")["solve_count"], 0)
        with self.assertRaisesRegex(ValueError, "No turns"):
            run("accept", folder)
        run("analyze", folder, "--calibration", self.calibration)
        self.assertEqual(run("accept", folder)["move_count"], 6)
        self.assertEqual(run("habits")["solve_count"], 1)
        result = run("train", "--model", model, "--epochs", 1,
                     "--history", pipeline.DATA / "solves.json")
        self.assertEqual(result["metrics"]["turns"], 6)
        scramble = "R2 L D B F2 U"
        prediction = run("predict", "--model", model, "--scramble", scramble)
        moves = [MOVE_IDS[t["move"]] for t in prediction["turn_estimates"]]
        self.assertEqual(geometry().locations(parse_scramble(scramble) + moves), list(range(54)))
        path = folder / "draft.json"
        draft = pipeline.load(path)
        draft["duration"] += 0.1
        pipeline.save(path, draft)
        with self.assertRaisesRegex(ValueError, "Draft changed"):
            run("habits")

    def test_uncalibrated(self):
        """Verify motion detection and empty move proposals without calibration.

        Args:
            None.

        Returns:
            None.
        """
        result = vision.analyze(self.video, self.scramble)
        self.assertEqual(result["moves"], [])
        self.assertEqual(len(result["pauses"]), 1)
        self.assertFalse(result["diagnostics"]["calibrated"])

    def test_translated_grid(self):
        """Check turn reconstruction while the synthetic sticker grid moves.

        Args:
            None.

        Returns:
            None.
        """
        translated = self.video.with_name("translated.avi")
        reader = cv2.VideoCapture(str(self.video))
        writer = cv2.VideoWriter(str(translated), cv2.VideoWriter_fourcc(*"MJPG"), 30, (400, 120))
        try:
            for shift in range(39):
                ok, frame = reader.read()
                self.assertTrue(ok)
                writer.write(cv2.copyMakeBorder(frame, 0, 0, shift, 80-shift, cv2.BORDER_CONSTANT))
        finally:
            reader.release()
            writer.release()
        config = json.loads(self.calibration.read_text())
        config.update(size=[400, 120], track=True)
        self.calibration.write_text(json.dumps(config))
        result = vision.analyze(translated, self.scramble, self.calibration)
        self.assertTrue(result["diagnostics"]["tracking"])
        self.assertEqual([m["move"] for m in result["moves"]], self.solution)
        self.assertTrue(result["diagnostics"]["replay_solved"])

    def test_mismatched_size(self):
        """Verify rejection of calibration from a different video resolution.

        Args:
            None.

        Returns:
            None.
        """
        config = json.loads(self.calibration.read_text())
        config["size"][0] = 300
        self.calibration.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "resolutions"):
            vision.analyze(self.video, self.scramble, self.calibration)
