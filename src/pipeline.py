"""Local solve collection, review, training and prediction."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from . import DATA, ROOT, cfop, main

HISTORY = DATA / "csTimerExport_20261229_131438.csv"


def load(path):
    """Read a UTF-8 JSON file.

    Args:
        path: Path to the JSON document.

    Returns:
        Decoded Python value.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    """Serialize finite JSON and atomically replace the destination.

    Args:
        path: Destination Path in an existing directory.
        data: JSON-compatible object to persist.

    Returns:
        None.
    """
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(content.encode())
    Path(temp.name).replace(path)


def fingerprint(data):
    """Compute a stable digest of a draft regardless of dictionary key order.

    Args:
        data: JSON-compatible draft contents.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def validate(data):
    """Replay a nonempty draft and check any manually supplied OLL look count.

    Args:
        data: Draft containing scramble, moves, duration and optional oll_looks.

    Returns:
        CFOP analysis with an optional reviewed look count.
    """
    if not data["moves"]:
        raise ValueError("No turns recorded. Review the clip and add timed turns.")
    result = cfop.analyze(data["scramble"], data["moves"], data["duration"])
    looks = data.get("oll_looks")
    if looks is not None:
        if type(looks) is not int or looks not in (1, 2):
            raise ValueError("oll_looks must be 1, 2 or null")
        if not result["stages"][2]["move_count"]:
            raise ValueError("Cannot label a skipped OLL")
        result["last_layer"]["reviewed_looks"] = looks
    return result


def reviewed(folder):
    """Verify acceptance digests and replay all approved drafts in the library.

    Args:
        folder: Root Path containing one folder per solve.

    Returns:
        Validated draft dictionaries ordered by recording timestamp.
    """
    records = []
    for marker in folder.glob("*/accepted.json"):
        data = load(marker.with_name("draft.json"))
        if load(marker)["digest"] != fingerprint(data):
            raise ValueError(f"Draft changed. Review and accept again in {marker.parent}")
        validate(data)
        records.append(data)
    return sorted(records, key=lambda r: r["recorded_at"])


def acquire(args, folder):
    """Capture or copy a clip, preserve the source and write observations and a draft.

    Args:
        args: Parsed record or import options.
        folder: Library Path for the new solve directory.

    Returns:
        Cancellation flag or folder path, turn count, duration and diagnostics.
    """
    from . import vision
    from . import capture

    main.parse_scramble(args.scramble)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        pending = Path(scratch)
        if args.command == "record":
            video = pending / "solve.mp4"
            if capture.record(video, args.scramble, args.camera) is None:
                return {"cancelled": True}
        else:
            video = pending / ("solve" + args.video.suffix.lower())
            shutil.copy2(args.video, video)
        destination = folder / f"solve-{pending.name}"
        pending.rename(destination)
    video = destination / video.name
    save(destination / "source.json", dict(scramble=args.scramble, video=video.name))
    try:
        proposal = vision.analyze(video, args.scramble, args.calibration)
    except Exception as error:
        raise ValueError(f"Video retained at {video}. Analysis failed: {error}") from error
    save(destination / "observations.json", proposal)
    draft = dict(scramble=args.scramble, video=video.name,
                 recorded_at=video.stat().st_mtime, duration=proposal["duration"],
                 moves=proposal["moves"])
    save(destination / "draft.json", draft)
    return {"folder": str(destination), "turns": len(draft["moves"]),
            "duration": draft["duration"], "diagnostics": proposal.get("diagnostics")}


def run(args):
    """Dispatch one pipeline command and perform its requested file or model operations.

    Args:
        args: Namespace returned by the pipeline argument parser.

    Returns:
        Command-specific JSON-compatible result dictionary.
    """
    folder = args.library
    command = args.command
    if command in ("record", "import"):
        return acquire(args, folder)
    if command == "calibrate":
        from . import vision
        vision.calibrate(args.video, args.output, track=args.track)
        return {"calibration": str(args.output)}
    if command in ("review", "accept", "analyze"):
        path = args.folder / "draft.json"
        if command == "analyze" and not path.exists():
            data = load(path.with_name("source.json"))
            data.update(moves=[], recorded_at=(args.folder / data["video"]).stat().st_mtime)
        else:
            data = load(path)
        if command == "accept":
            if args.oll_looks:
                data["oll_looks"] = args.oll_looks
            result = validate(data)
            if args.oll_looks:
                save(path, data)
            save(path.with_name("accepted.json"), {"digest": fingerprint(data)})
            return result
        video = args.folder / data["video"]
        if command == "review":
            from . import capture
            capture.review(video, data["moves"], lambda: save(path, data))
            return {"draft": str(path)}
        from . import vision
        proposal = vision.analyze(video, data["scramble"], args.calibration)
        save(path.with_name("observations.json"), proposal)
        if not data["moves"]:
            data["moves"] = proposal["moves"]
            data["duration"] = proposal["duration"]
            save(path, data)
        return {"observations": str(path.with_name("observations.json")),
                "turns": len(proposal["moves"]), "draft_turns": len(data["moves"])}
    if command == "habits":
        return cfop.habits([validate(r) for r in reviewed(folder)])
    from . import neural
    if command == "predict":
        return neural.predict(args.model, args.scramble)
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    records = reviewed(folder)
    history, dnfs = main.read_solves(args.history)
    seen = {(tuple(main.parse_scramble(s.scramble)), int(s.seconds * 100)) for s in history}
    for record in records:
        key = (tuple(main.parse_scramble(record["scramble"])), int(record["duration"] * 100))
        if key in seen:
            raise ValueError(f"Repeated scramble and time in training data: {record['scramble']}")
        seen.add(key)
    metrics = neural.train(history, records, args.model, args.epochs)
    return {"history": len(history), "dnfs": dnfs, "reviewed": len(records),
            "model": str(args.model), "metrics": metrics}


def parser():
    """Register the recording, review, training and prediction commands.

    Args:
        None.

    Returns:
        Configured argparse.ArgumentParser.
    """
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--library", type=Path, default=ROOT / "recordings")
    commands = cli.add_subparsers(dest="command", required=True)
    calibration = commands.add_parser("calibrate", help="mark grids and colors on a clip")
    calibration.add_argument("video", type=Path)
    calibration.add_argument("output", type=Path)
    calibration.add_argument("--track", action="store_true", help="track small grid translations")
    for name in ("import", "record"):
        task = commands.add_parser(name)
        if name == "import":
            task.add_argument("video", type=Path)
        else:
            task.add_argument("--camera", type=int, default=0)
        task.add_argument("--scramble", required=True)
        task.add_argument("--calibration", type=Path)
    for name in ("analyze", "review", "accept"):
        task = commands.add_parser(name)
        task.add_argument("folder", type=Path)
        if name == "analyze":
            task.add_argument("--calibration", type=Path, required=True)
        if name == "accept":
            task.add_argument("--oll-looks", type=int, choices=(1, 2))
    commands.add_parser("habits")
    for name in ("train", "predict"):
        task = commands.add_parser(name)
        task.add_argument("--model", type=Path, default=ROOT / "models" / "personal.pt")
        if name == "train":
            task.add_argument("--history", type=Path, default=HISTORY if HISTORY.exists()
                              else main.default_data_path())
            task.add_argument("--epochs", type=int, default=20)
        else:
            task.add_argument("--scramble", required=True)
    return cli


def cli():
    """Parse the pipeline command and print its JSON result.

    Args:
        None.

    Returns:
        None on success. Invalid commands exit through argparse.
    """
    command_parser = parser()
    try:
        print(json.dumps(run(command_parser.parse_args()), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        command_parser.error(str(error))


if __name__ == "__main__":
    cli()
