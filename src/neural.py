"""Timing and turn prediction from chronological history and reviewed videos."""
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import routes
from .main import (FEATURE_NAMES, MOVE_IDS, MOVE_NAMES, PaceHistory, cube_features,
                  geometry, parse_scramble, Solve)


def time_net():
    """Build a fresh network for predicting log-time deviations.

    Args:
        None.

    Returns:
        Untrained PyTorch sequential model with 18 inputs and one output.
    """
    return nn.Sequential(nn.Linear(len(FEATURE_NAMES) + 4, 32), nn.SiLU(),
                         nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))


def move_net():
    """Build a network for turn classification and timing.

    Args:
        None.

    Returns:
        Untrained model producing 18 turn logits and two raw timing values per row.
    """
    # 54 sticker positions x six colors, previous move or beginning of sequence.
    return nn.Sequential(nn.Linear(54 * 6 + 19, 96), nn.ReLU(),
                         nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 20))


def encode_turns(features):
    """One-hot encode sticker colors and the preceding move.

    Args:
        features: Rows containing 54 color indices and one previous-move index.

    Returns:
        Float tensor with 343 columns per observation.
    """
    colors = torch.as_tensor(features, dtype=torch.long)
    stickers = F.one_hot(colors[:, :-1], num_classes=6).flatten(1)
    previous = F.one_hot(colors[:, -1], num_classes=19)
    return torch.cat([stickers, previous], dim=1).float()


def turn_input(state, previous):
    """Convert a sticker permutation into position-ordered color observations.

    Args:
        state: Sticker positions indexed by original sticker ID.
        previous: Previous move ID or 18 at solve start.

    Returns:
        List of 54 color IDs followed by the previous move ID.
    """
    colors = [0] * 54
    for source, target in enumerate(state):
        colors[target] = source // 9
    return colors + [previous]


def turn_rows(records):
    """Replay reviewed solves to build supervised samples and collect last-layer algorithms.

    Args:
        records: Chronological solved drafts with timed turns and total duration.

    Returns:
        Feature tensor, target tensor, cumulative turn counts and case dictionary.
    """
    features, targets, ends = [], [], []
    learned = {"oll": {}, "pll": {}}
    for record in records:
        state = tuple(geometry().locations(parse_scramble(record["scramble"])))
        states, moves = [state], []
        previous, end = 18, 0.
        for event in record["moves"]:
            move = MOVE_IDS[event["move"]]
            start, finish = event["start"], event["end"]
            if not end <= start < finish <= record["duration"]:
                raise ValueError("Invalid move timestamps")
            features.append(turn_input(state, previous))
            targets.append([move, start - end, finish - start])
            state = routes.apply(state, (move,))
            states.append(state)
            moves.append(move)
            previous, end = move, finish
        if not moves or state != tuple(range(54)):
            raise ValueError("Training requires complete, solved reconstructions")
        routes.collect_algorithms(states, moves, learned)
        ends.append(len(features))
    return torch.tensor(features), torch.tensor(targets), ends, learned


def fit_time(x, y, epochs):
    """Normalize features and fit a regression network to centered log durations.

    Args:
        x: Tensor of cube and pace features, one row per solve.
        y: Vector of natural log durations in seconds.
        epochs: Number of full training passes.

    Returns:
        Dictionary containing feature scaling, target median and model weights.
    """
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.25)
    x = (x - mean) / scale
    model = time_net()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    center = y.median()
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(128):
            residual = model(x[batch]).flatten()
            loss = F.smooth_l1_loss(residual, y[batch] - center, beta=0.07)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return dict(mean=mean, scale=scale, center=center, weights=model.state_dict())


@torch.no_grad()
def estimate_time(fitted, x):
    """Apply saved scaling and regression weights and reverse the log transform.

    Args:
        fitted: Dictionary produced by fit_time.
        x: Unscaled cube and pace feature matrix.

    Returns:
        Vector of predicted durations in seconds.
    """
    model = time_net()
    model.load_state_dict(fitted["weights"])
    normalized = (x - fitted["mean"]) / fitted["scale"]
    return (model(normalized).flatten() + fitted["center"]).exp()


def move_seconds(output):
    """Transform the two raw timing channels into positive durations.

    Args:
        output: Batched output of the turn network.

    Returns:
        Two-column tensor of pre-turn gap and turn duration in seconds.
    """
    return 0.1 * F.softplus(output[:, 18:])


def fit_moves(x, y, epochs):
    """Optimize turn classification and gap and execution timing losses jointly.

    Args:
        x: Raw sticker and previous-turn feature rows.
        y: Rows of move ID, preceding gap and turn duration in seconds.
        epochs: Number of full training passes.

    Returns:
        Trained PyTorch turn network.
    """
    model = move_net()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(256):
            output = model(encode_turns(x[batch]))
            loss = F.cross_entropy(output[:, :18], y[batch, 0].long())
            loss += F.smooth_l1_loss(move_seconds(output) * 10, y[batch, 1:] * 10)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def train(history: list[Solve], records: list[dict], output: Path, epochs: int = 20):
    """Evaluate on chronological holdouts, refit on all examples and save a checkpoint atomically.

    Args:
        history: Completed historical Solve objects in chronological order.
        records: Newer reviewed solve dictionaries in chronological order.
        output: Destination Path for the PyTorch checkpoint.
        epochs: Training passes for each evaluation and final fit.

    Returns:
        Sample counts and available timing and turn validation metrics.
    """
    if epochs < 1 or not (history or records):
        raise ValueError("Need at least one epoch and one completed solve")
    torch.manual_seed(42)
    pace = PaceHistory()
    features, logs = [], []
    times = [(s.scramble, s.seconds) for s in history]
    times.extend((r["scramble"], r["duration"]) for r in records)
    for scramble, seconds in times:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid solve duration")
        features.append(list(cube_features(scramble)) + pace.features())
        logs.append(math.log(seconds))
        pace.add(logs[-1])
    x, y = torch.tensor(features), torch.tensor(logs)
    metrics = {"time_solves": len(times), "reviewed_solves": len(records)}
    split = int(0.8 * len(times))
    if split:
        fitted = fit_time(x[:split], y[:split], epochs)
        truth = y[split:].exp()
        estimated = estimate_time(fitted, x[split:])
        baseline = 15 * torch.exp(x[split:, -3] * 0.25)
        metrics.update(time_test_solves=len(truth),
                       time_mae_seconds=(estimated - truth).abs().mean().item(),
                       pace_mae_seconds=(baseline - truth).abs().mean().item())
    checkpoint = dict(version=1, time=fit_time(x, y, epochs), pace=pace.features(),
                      reviewed=len(records), policy=None, learned={"oll": {}, "pll": {}})
    if records:
        x, y, ends, learned = turn_rows(records)
        metrics["turns"] = len(y)
        split = int(len(records) * 0.8)
        if split:
            boundary = ends[split - 1]
            model = fit_moves(x[:boundary], y[:boundary], epochs)
            with torch.no_grad():
                pred = torch.cat([model(encode_turns(batch)) for batch in x[boundary:].split(512)])
                hit = pred[:, :18].argmax(1) == y[boundary:, 0]
                errors = (move_seconds(pred) - y[boundary:, 1:]).abs().mean(0)
                metrics.update(move_test_solves=len(records) - split, move_test_turns=len(hit),
                               next_move_accuracy=hit.float().mean().item(),
                               gap_mae_seconds=errors[0].item(), turn_mae_seconds=errors[1].item())
        checkpoint["policy"] = fit_moves(x, y, epochs).state_dict()
        checkpoint["learned"] = {
            stage: {case: sorted(algs) for case, algs in cases.items()}
            for stage, cases in learned.items()
        }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return metrics


def choose(policy, state, previous, options):
    """Rank candidate sequences by turn likelihood and length, using shortest length without a policy.

    Args:
        policy: Trained turn model or None.
        state: Sticker positions at the decision point.
        previous: Last move ID or 18 at solve start.
        options: Nonempty collection of legal move sequences.

    Returns:
        Selected candidate sequence of move IDs.
    """
    if policy is None or len(options) == 1:
        return min(options, key=len)
    rows, targets = [], []
    for sequence in options:
        current, last = state, previous
        for move in sequence:
            rows.append(turn_input(current, last))
            targets.append(move)
            current = routes.apply(current, (move,))
            last = move
    logits = policy(encode_turns(rows))[:, :18]
    scores = -F.cross_entropy(logits, torch.tensor(targets), reduction="none")
    groups = scores.split([len(seq) for seq in options])

    def score(candidate):
        """Penalize long sequences when comparing average log likelihoods.

        Args:
            candidate: Pair of move sequence and tensor of per-turn log
                probabilities.

        Returns:
            Scalar ranking score, with larger values preferred.
        """
        sequence, log_probs = candidate
        return log_probs.mean().item() - 0.04 * len(sequence)

    return max(zip(options, groups), key=score)[0]


@torch.no_grad()
def predict(model: Path, scramble: str):
    """Estimate total time, select CFOP steps and verify that the combined route solves the cube.

    Args:
        model: Path to a saved network checkpoint.
        scramble: Outer-face scramble in white-up, green-front coordinates.

    Returns:
        Seconds, solution text, training provenance and optional per-turn estimates
        in a dictionary.
    """
    checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1:
        raise ValueError("Unsupported model version")
    x = torch.tensor([list(cube_features(scramble)) + checkpoint["pace"]])
    seconds = estimate_time(checkpoint["time"], x).item()
    policy = None
    if checkpoint["policy"] is not None:
        policy = move_net()
        policy.load_state_dict(checkpoint["policy"])
    state = tuple(geometry().locations(parse_scramble(scramble)))
    moves, rows = [], []
    previous = 18
    for stage in ("cross", "f2l", "oll", "pll"):
        while True:
            if stage == "cross":
                options = routes.cross_choices(state)
            elif stage == "f2l":
                options = routes.pair_choices(state)
            else:
                options = routes.last_choices(state, stage, checkpoint["learned"])
            if not options:
                break
            for move in choose(policy, state, previous, options):
                rows.append(turn_input(state, previous))
                moves.append(MOVE_NAMES[move])
                state = routes.apply(state, (move,))
                previous = move
    if state != tuple(range(54)):
        raise RuntimeError("Predicted path failed solved-state validation")
    result = dict(seconds=seconds if moves else 0., solution=" ".join(moves),
                  reviewed_solves=checkpoint["reviewed"],
                  provenance="Neural time estimate, " + ("personal policy ranking of CFOP paths"
                              if policy else "generic CFOP path (no reviewed moves)"))
    if policy and moves:
        timing = move_seconds(policy(encode_turns(rows))).tolist()
        result["turn_estimates"] = [
            dict(move=move, gap_seconds=gap, turn_seconds=duration)
            for move, (gap, duration) in zip(moves, timing)
        ]
    return result
