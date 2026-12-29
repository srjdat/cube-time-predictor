"""Webcam capture and keyboard review. All media stays local."""
import math
import time

import cv2

def show(frame, lines, delay=10):
    """Resize a frame, overlay instructions and poll the preview window.

    Args:
        frame: OpenCV BGR image.
        lines: Text lines to draw from the top.
        delay: Milliseconds to wait, or zero to wait for a key.

    Returns:
        Key code, 255 on timeout or 27 when the window closes.
    """
    height, width = frame.shape[:2]
    scale = min(1100 / width, 680 / height)
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    for index, line in enumerate(lines):
        origin = (10, 25 + index * 26)
        for color, width in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
            cv2.putText(preview, line, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, width, cv2.LINE_AA)
    cv2.imshow("Cube", preview)
    key = cv2.waitKey(delay) & 255
    return 27 if cv2.getWindowProperty("Cube", cv2.WND_PROP_VISIBLE) < 1 else key


def record(path, scramble, camera):
    """Record between Space presses and resample frames to a 60 fps time base.

    Args:
        path: Destination MPEG-4 file path.
        scramble: Scramble text shown before recording.
        camera: OpenCV camera device index.

    Returns:
        Encoded duration in seconds or None on cancellation.
    """
    stream = cv2.VideoCapture(camera)
    writer = None
    fps = 60
    written = 0
    try:
        stream.set(cv2.CAP_PROP_FPS, fps)
        while True:
            ok, frame = stream.read()
            if not ok:
                raise ValueError("Cannot read webcam. Check camera index and permissions.")
            now = time.monotonic()
            if writer is None:
                key = show(frame, [scramble, "Space to start, Esc to cancel"])
                if key == 27:
                    return None
                if key != 32:
                    continue
                start = time.monotonic()
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, frame.shape[1::-1])
                if not writer.isOpened():
                    raise ValueError("Could not open video writer")
                previous = frame
                continue
            elapsed = now - start
            while written < int(elapsed * fps):
                writer.write(previous)
                written += 1
            previous = frame
            key = show(frame, [f"{elapsed:.2f} s    Space to finish, Esc to cancel"])
            if key == 27:
                return None
            if key == 32 and written:
                writer.write(frame)
                return (written + 1) / fps
    finally:
        stream.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def review(path, moves, save):
    """Step through a clip, editing the supplied move list and saving each change.

    Args:
        path: Path to the recorded video.
        moves: Mutable list of timed turn dictionaries.
        save: Zero-argument callback that persists the edited list.

    Returns:
        None.
    """
    stream = cv2.VideoCapture(str(path))
    position = 0
    mark = None
    try:
        fps = stream.get(cv2.CAP_PROP_FPS)
        count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read video timing")
        while True:
            stream.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = stream.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {position}")
            now = position / fps
            nearest = min(moves, key=lambda m: abs((m["start"] + m["end"]) / 2 - now),
                          default=None)
            selected = "No moves"
            if nearest:
                selected = (f"Nearest #{moves.index(nearest)+1}: {nearest['move']} "
                            f"{nearest['start']:.3f} - {nearest['end']:.3f}")
            key = show(frame, [f"{now:.3f}s   {position+1}/{count}   " + selected,
                         "a/d frame   j/l 0.5s   x delete nearest   q exit",
                         "s mark start   e mark end and enter turn",
                         "" if mark is None else f"Start {mark:.3f}"], 100)
            jump = max(1, round(fps / 2))
            if key in (27, ord("q")):
                return
            if key == ord("s"):
                mark = now
            elif key == ord("x") and nearest:
                moves.remove(nearest)
                save()
            elif key == ord("e") and mark is not None and now > mark:
                face = chr(show(frame, ["Face? U R F D L B (white U, green F)"], 0)).upper()
                if face not in "URFDLB":
                    continue
                suffix = chr(show(frame, [f"{face}   Space = clockwise, 2 = half, ' = inverse"], 0))
                if suffix in " 2'":
                    move = face + suffix.strip()
                    moves.append(dict(move=move, start=mark, end=now))
                    moves.sort(key=lambda m: m["start"])
                    save()
                    mark = None
            step = {"a": -1, "d": 1, "j": -jump, "l": jump}.get(chr(key), 0)
            position = max(0, min(count - 1, position + step))
    finally:
        stream.release()
        cv2.destroyAllWindows()
