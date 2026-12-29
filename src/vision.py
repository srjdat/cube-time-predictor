"""Fixed-camera sticker sampling and legal-turn decoding. See VISION.md."""

import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .main import FACE_NORMALS, MOVE_NAMES, geometry, parse_scramble

FACES = tuple(FACE_NORMALS)
COLORS = ("white", "red", "green", "yellow", "orange", "blue")


def _open(video):
    """Open a recording and check its nominal frame rate.

    Args:
        video: Video file path.

    Returns:
        OpenCV capture to release after use and its frames per second.
    """
    stream = cv2.VideoCapture(str(video))
    fps = stream.get(cv2.CAP_PROP_FPS)
    if not stream.isOpened() or not math.isfinite(fps) or fps <= 0:
        stream.release()
        raise ValueError(f"Cannot read video or frame rate from {video}")
    return stream, fps


def _sample(frame, points, radius):
    """Take the median color around each point, clamping at image edges.

    Args:
        frame: BGR video frame.
        points: Integer pixel coordinates in an N by 2 array.
        radius: Half-width of each square patch in pixels.

    Returns:
        Unsigned 8-bit array of BGR triples, one per point.
    """
    offsets = np.arange(-radius, radius + 1)
    x = points[:, 0, None, None] + offsets[None, :, None]
    y = points[:, 1, None, None] + offsets[None, None, :]
    patches = frame[y.clip(0, frame.shape[0]-1), x.clip(0, frame.shape[1]-1)]
    return np.median(patches, axis=(1, 2)).astype(np.uint8)


def _grid(corners):
    """Project nine sticker centers onto each calibrated quadrilateral.

    Args:
        corners: Three sets of four clockwise image corners starting at upper left.

    Returns:
        27 integer pixel pairs in top, front and right row-major order.
    """
    corners = np.asarray(corners, np.float32)
    if corners.shape != (3, 4, 2) or not np.isfinite(corners).all():
        raise ValueError("Expected four corners for each of three faces")
    square = np.float32([[0, 0], [3, 0], [3, 3], [0, 3]])
    centers = np.float32([[x+.5, y+.5] for y in range(3) for x in range(3)])
    samples = []
    for face in corners:
        if not cv2.isContourConvex(face) or cv2.contourArea(face, oriented=True) < 100:
            raise ValueError("Click each face clockwise starting at its top left")
        transform = cv2.getPerspectiveTransform(square, face)
        samples.extend(cv2.perspectiveTransform(centers[None], transform)[0])
    return np.rint(samples).astype(int)


def calibrate(video: Path, output: Path, track=False):
    """Collect six color samples and three face outlines and write calibration JSON.

    Args:
        video: Clip containing a clear three-face view.
        output: Destination Path for the calibration file.
        track: Whether to enable optical flow for grid translation.

    Returns:
        None.
    """
    stream, fps = _open(video)
    title = "Cube calibration"
    points = []
    labels = [f"Click a {color} sticker ({face})" for color, face in zip(COLORS, FACES)]
    labels.extend(f"{face} face: {corner}" for face in ("Top", "Front", "Right")
                  for corner in ("upper left", "upper right", "lower right", "lower left"))
    try:
        ok, frame = stream.read()
        if not ok:
            raise ValueError("Empty video")
        height, width = frame.shape[:2]
        scale = min(1100 / width, 700 / height)
        cv2.namedWindow(title)

        def click(event, x, y, flags, param):
            """Record a left-click in original image coordinates until calibration is complete.

            Args:
                event: OpenCV mouse event code.
                x: Horizontal preview coordinate.
                y: Vertical preview coordinate.
                flags: Unused OpenCV modifier flags.
                param: Unused callback data.

            Returns:
                None.
            """
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(labels):
                points.append((int(x / scale), int(y / scale)))

        cv2.setMouseCallback(title, click)
        while True:
            view = cv2.resize(frame, None, fx=scale, fy=scale)
            for point in points:
                cv2.circle(view, tuple(np.rint(np.array(point)*scale).astype(int)), 4, (0, 0, 255), 2)
            ready = len(points) == len(labels)
            prompt = labels[len(points)] if not ready else "Enter to save"
            if ready:
                try:
                    corners = np.array(points[6:]).reshape(3, 4, 2)
                    for point in _grid(corners):
                        cv2.circle(view, tuple(np.rint(point*scale).astype(int)), 3, (0, 0, 0), -1)
                except ValueError as error:
                    prompt = str(error)
                    ready = False
            cv2.putText(view, prompt + "   n: advance  u: undo  q: quit", (6, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (250, 250, 250), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(40) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Calibration cancelled")
            if key == ord("u") and points:
                points.pop()
            if key == ord("n") and not points:
                for _ in range(max(1, round(fps / 10))):
                    ok, next_frame = stream.read()
                    if not ok:
                        break
                    frame = next_frame
            if ready and key in (10, 13):
                palette = _sample(frame, np.array(points[:6]), 3)
                data = {"size": [width, height], "palette": palette.tolist(),
                        "corners": corners.tolist(), "track": track}
                output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
                return
    finally:
        stream.release()
        cv2.destroyAllWindows()


@lru_cache(maxsize=1)
def _poses():
    """Enumerate all 24 legal camera orientations.

    Args:
        None.

    Returns:
        Cached mapping from top, front and right color IDs to 27 sticker indices.
    """
    stickers = {sticker: i for i, sticker in enumerate(geometry().stickers)}
    result = {}
    for top, front in itertools.permutations(FACES, 2):
        up = np.array(FACE_NORMALS[top])
        forward = np.array(FACE_NORMALS[front])
        if up @ forward:
            continue
        right = np.cross(up, forward)
        key = (FACES.index(top), FACES.index(front), tuple(FACE_NORMALS.values()).index(tuple(right)))
        indices = []
        for normal, across, down in ((up, right, forward), (forward, right, -up), (right, -forward, -up)):
            for row, col in itertools.product((-1, 0, 1), repeat=2):
                position = normal + row*down + col*across
                indices.append(stickers[tuple(position), tuple(normal)])
        result[key] = np.array(indices)
    return result


def _lab(bgr):
    """Convert sampled BGR colors to OpenCV Lab coordinates.

    Args:
        bgr: Unsigned 8-bit array of BGR triples.

    Returns:
        Floating-point array of Lab triples in OpenCV channel ranges.
    """
    return cv2.cvtColor(bgr[None], cv2.COLOR_BGR2LAB)[0].astype(float)


class GridTracker:
    """Estimate shared translation from distributed, bidirectionally stable tracks."""

    def __init__(self, corners):
        """Set up tracking anchors at sticker boundaries and reset displacement.

        Args:
            corners: Calibrated quadrilaterals for the three visible faces.

        Returns:
            None.
        """
        # Sticker interiors are flat. Track patches near internal sticker borders.
        centers = _grid(corners).astype(np.float32).reshape(3, 3, 3, 2)
        self.anchors = (centers[:, :-1, :-1] + centers[:, 1:, 1:]) / 2
        self.anchors = self.anchors.reshape(-1, 2)
        self.spacing = np.linalg.norm(centers[0, 0, 0] - centers[0, 0, 1])
        self.offset = np.zeros(2, dtype=np.float32)
        self.previous = None
        self.rejected = 0

    def update(self, gray, points):
        """Estimate shared motion with forward and backward optical flow and reject outliers.

        Args:
            gray: Current grayscale video frame.
            points: Original sticker sample coordinates used to check image bounds.

        Returns:
            Cumulative x and y offset in pixels, retaining the last reliable
            estimate on failure.
        """
        previous, self.previous = self.previous, gray
        if previous is None:
            return self.offset
        source = self.anchors + self.offset
        target, good, error = cv2.calcOpticalFlowPyrLK(previous, gray, source, None)
        back, stable, _ = cv2.calcOpticalFlowPyrLK(gray, previous, target, None)
        delta = target - source
        valid = ((good & stable).ravel().astype(bool) & (error.ravel() < 30)
                 & (np.linalg.norm(back - source, axis=1) < 1.5)
                 & (np.linalg.norm(delta, axis=1) < self.spacing * .8))
        if valid.sum() >= 6:
            median = np.median(delta[valid], axis=0)
            inliers = valid & (np.linalg.norm(delta - median, axis=1) < 2)
            if inliers.sum() >= 6:
                proposed = self.offset + np.median(delta[inliers], axis=0)
                shifted = points + proposed
                if ((shifted >= 1).all() and (shifted < np.array(gray.shape[::-1])-1).all()
                        and np.linalg.norm(proposed) <= self.spacing * 3):
                    self.offset = proposed
                    return self.offset
        self.rejected += 1
        return self.offset


class Decoder:
    """Accumulate mismatches over a beam of physically possible sticker states."""

    def __init__(self, config, scramble, size):
        """Validate calibration and seed the candidate search from the scramble.

        Args:
            config: Calibration dictionary with palette, corners, size and optional
                tracking.
            scramble: Canonical scramble notation.
            size: Video width and height in pixels.

        Returns:
            None.
        """
        if not isinstance(config, dict) or not {"size", "corners", "palette"} <= config.keys():
            raise ValueError("Calibration requires size, corners and palette")
        if list(size) != config["size"]:
            raise ValueError("Calibration and recording resolutions differ")
        self.points = _grid(config["corners"])
        self.tracker = GridTracker(config["corners"]) if config.get("track") else None
        if (self.points < 0).any() or (self.points >= size).any():
            raise ValueError("Calibration points outside frame")
        palette = np.asarray(config["palette"], dtype=float)
        if palette.shape != (6, 3) or not ((0 <= palette) & (palette <= 255)).all():
            raise ValueError("Invalid calibration palette")
        self.palette = _lab(palette.astype(np.uint8))
        self.radius = max(1, min(5, round(np.linalg.norm(self.points[0]-self.points[1]) / 10)))
        self.perms = np.vstack([np.arange(54), np.argsort(geometry().moves, axis=1)])
        self.solved = np.repeat(np.arange(6), 9)
        self.states = self.solved[np.argsort(geometry().locations(parse_scramble(scramble)))][None]
        self.costs = np.zeros(1)
        self.paths = [()]
        self.frames = 0
        self.poses = []

    def observe(self, frame, index):
        """Classify visible stickers and update candidate histories for reliable frames.

        Args:
            frame: BGR image from the recording.
            index: Zero-based frame number.

        Returns:
            None.
        """
        points = self.points
        if self.tracker:
            offset = self.tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), points)
            points = points + np.rint(offset).astype(int)
        samples = _lab(_sample(frame, points, self.radius))
        distance = np.linalg.norm(samples[:, None] - self.palette, axis=2)
        colors = distance.argmin(axis=1)
        nearest, second = np.partition(distance, 1, axis=1)[:, :2].T
        reliable = (nearest < 55) & (second-nearest > 6)
        centers = [4, 13, 22]
        pose = tuple(int(value) for value in colors[centers])
        if not reliable[centers].all() or pose not in _poses() or reliable.sum() < 16:
            return
        if not self.poses or self.poses[-1][1] != pose:
            self.poses.append((index, pose))
        indices = _poses()[pose][reliable]
        candidates = self.states[:, self.perms].reshape(-1, 54)
        mismatches = (candidates[:, indices] != colors[reliable]).sum(axis=1)
        # Penalize introducing turns on noisy frames. A static state costs zero extra.
        costs = np.repeat(self.costs, len(self.perms)) + mismatches
        costs.reshape(-1, len(self.perms))[:, 1:] += 2.5
        selected, paths, seen = [], [], set()
        for candidate in np.argsort(costs, kind="stable"):
            key = candidates[candidate].tobytes()
            if key in seen:
                continue
            seen.add(key)
            parent, turn = divmod(int(candidate), len(self.perms))
            path = self.paths[parent]
            if turn:
                path += ((index, MOVE_NAMES[turn-1]),)
            paths.append(path)
            selected.append(candidate)
            if len(selected) == 32:
                break
        self.states = candidates[selected]
        self.costs = costs[selected]
        self.paths = paths
        self.frames += 1

    def result(self, fps, motion):
        """Estimate turn intervals for the best candidate using preceding motion.

        Args:
            fps: Video frames per second.
            motion: Per-frame motion flags.

        Returns:
            Pair of timed move dictionaries as a list and decoder diagnostics.
        """
        moves = []
        for index, move in self.paths[0]:
            # Estimate onset from the motion burst preceding the observed new state.
            start = index
            limit = moves[-1]["end"] if moves else 0
            while start > 0 and motion[start] and (index-start)/fps < .14 and (start-1)/fps >= limit:
                start -= 1
            moves.append({"move": move, "start": start/fps, "end": (index+1)/fps})
        return moves, {
            "aligned_frames": self.frames,
            "tracking": bool(self.tracker),
            "rejected_tracks": self.tracker.rejected if self.tracker else 0,
            "replay_solved": bool(np.array_equal(self.states[0], self.solved)),
            "orientations": [{"time": i/fps, "top_front_right": "".join(FACES[k] for k in pose)}
                             for i, pose in self.poses],
        }


def _pauses(motion, fps):
    """Locate internal quiet spans of at least 0.30 seconds between moving frames.

    Args:
        motion: Motion flag for each frame.
        fps: Video frames per second.

    Returns:
        List of start and end times in seconds as dictionaries.
    """
    moving = np.flatnonzero(motion)
    return [{"start": (int(a)+1)/fps, "end": int(b)/fps}
            for a, b in zip(moving, moving[1:]) if (b-a-1)/fps >= .30]


def analyze(video: Path, scramble: str, calibration=None):
    """Decode a video, measure low motion and optionally infer legal turns.

    Args:
        video: Path to one constant-frame-rate solve video.
        scramble: Canonical scramble string.
        calibration: Calibration JSON path or None for motion analysis alone.

    Returns:
        Dictionary of duration, proposed moves, pauses and diagnostics.
    """
    parse_scramble(scramble)
    config = json.loads(Path(calibration).read_text(encoding="utf8")) if calibration else None
    stream, fps = _open(video)
    decoder = previous = None
    motion = []
    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            if previous is None:
                height, width = frame.shape[:2]
                x, y, w, h = 0, 0, width, height
                if config is not None:
                    decoder = Decoder(config, scramble, (width, height))
                    x, y, w, h = cv2.boundingRect(np.int32(config["corners"]).reshape(-1, 2))
                    x, y = max(0, x), max(0, y)
            if decoder:
                decoder.observe(frame, len(motion))
            left, top = x, y
            if decoder and decoder.tracker:
                dx, dy = np.rint(decoder.tracker.offset).astype(int)
                left, top = max(0, x + dx), max(0, y + dy)
            small = cv2.resize(frame[top:top+h, left:left+w], (120, 100), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            motion.append(previous is not None and np.mean(cv2.absdiff(previous, gray) > 16) >= .012)
            previous = gray
    finally:
        stream.release()
    if not motion:
        raise ValueError("Video contains no decodable frames")
    moves, details = decoder.result(fps, motion) if decoder else ([], {})
    return {"duration": len(motion)/fps, "moves": moves, "pauses": _pauses(motion, fps),
            "diagnostics": {"fps": fps, "frames": len(motion), "calibrated": bool(decoder), **details}}
