"""Measure observable white-cross CFOP milestones on timed, canonical turns."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import median

from .main import FACE_NORMALS, MOVE_IDS, geometry, parse_scramble


PAUSE_SECONDS = 0.30
STAGES = ("cross", "f2l", "oll", "pll", "auf")
CUBE = geometry()
YELLOW = FACE_NORMALS["D"]
COLORS = [normal for _, normal in CUBE.stickers]
BOTTOM = [i for i, (pos, _) in enumerate(CUBE.stickers) if pos[1] == -1]
YELLOW_EDGES = [i for i in CUBE.edge_stickers if COLORS[i] == YELLOW]
SLOTS = {}
for corner, edge in CUBE.f2l_slots:
    x, _, z = CUBE.stickers[edge[0]][0]
    slot = ("R" if x > 0 else "L") + ("F" if z > 0 else "B")
    SLOTS[slot] = corner + edge


def _time(value):
    """Check that a timestamp is finite and nonnegative.

    Args:
        value: Numeric timestamp or duration in seconds.

    Returns:
        Time in seconds as a float.
    """
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative seconds.")
    return float(value)


def _replay(scramble, moves, duration):
    """Check move order, time bounds and solved replay.

    Args:
        scramble: Canonical scramble string.
        moves: Ordered turn records with move, start and end fields.
        duration: Total solve length in seconds.

    Returns:
        List of sticker states starting with the scrambled state.
    """
    if not isinstance(scramble, str) or not isinstance(moves, list):
        raise ValueError("Expected a scramble string and a list of timed moves.")
    states = [CUBE.locations(parse_scramble(scramble))]
    previous_end = 0
    for index, turn in enumerate(moves, 1):
        if not isinstance(turn, dict) or not isinstance(turn.get("move"), str):
            raise ValueError(f"Invalid move record {index}.")
        name = turn["move"]
        if name not in MOVE_IDS:
            raise ValueError(f"Invalid canonical outer turn at move {index}.")
        start, end = _time(turn.get("start")), _time(turn.get("end"))
        if not previous_end <= start < end <= duration:
            raise ValueError(f"Invalid or overlapping times at move {index}.")
        previous_end = end
        perm = CUBE.moves[MOVE_IDS[name]]
        states.append([perm[position] for position in states[-1]])
    if states[-1] != list(range(54)):
        raise ValueError("Reconstruction does not solve the supplied scramble.")
    return states


def _cross(state):
    """Check that all four white edges are home.

    Args:
        state: Positions indexed by original sticker ID.

    Returns:
        True if the white cross is solved.
    """
    # Locating a white sticker exactly also fixes its edge partner.
    return all(state[i] == i for i in CUBE.white_edges)


def _slots(state):
    """Test each F2L corner and edge against its home position.

    Args:
        state: Positions indexed by original sticker ID.

    Returns:
        List of solved slot names in canonical coordinates.
    """
    return [slot for slot, stickers in SLOTS.items() if all(state[i] == i for i in stickers)]


def _oriented(state):
    """Check whether all yellow stickers face the yellow center.

    Args:
        state: Positions indexed by original sticker ID.

    Returns:
        True if the yellow face is fully oriented.
    """
    return all(COLORS[state[i]] == YELLOW for i in range(54) if COLORS[i] == YELLOW)


def _pattern(state, orientation):
    """Normalize the last-layer pattern over four possible D adjustments.

    Args:
        state: Sticker positions after F2L or OLL.
        orientation: True for a yellow mask, False for relative side colors.

    Returns:
        Lexicographically smallest pattern string.
    """
    patterns = []
    for _ in range(4):
        visible = dict(zip(state, COLORS))
        labels = {YELLOW: "Y"}
        pattern = []
        for i in BOTTOM:
            color = visible[i]
            if orientation and color != YELLOW:
                pattern.append(".")
            else:
                pattern.append(labels.setdefault(color, str(len(labels))))
        patterns.append("".join(pattern))
        state = [CUBE.moves[MOVE_IDS["D"]][i] for i in state]
    return min(patterns)


def _milestones(states, moves):
    """Find the first cross, pair and orientation milestones and trailing adjustment.

    Args:
        states: Validated replay including the initial state.
        moves: Timed turns in replay order.

    Returns:
        Stage end indices, grouped slot events and last-layer diagnostics.
    """
    order = []
    seen = set()
    cross = None
    for index, state in enumerate(states):
        if not _cross(state):
            continue
        if cross is None:
            cross = index
        slots = _slots(state)
        new = [slot for slot in slots if slot not in seen]
        if new:
            order.append({"after_move": index, "slots": new})
            seen.update(new)
        if len(slots) == 4:
            f2l = index
            break

    # The final solved state guarantees all milestones exist.
    edge_checkpoint = None
    for index in range(f2l, len(states)):
        state = states[index]
        if not _cross(state) or len(_slots(state)) != 4:
            continue
        if _oriented(state):
            oll = index
            break
        if edge_checkpoint is None and all(COLORS[state[i]] == YELLOW for i in YELLOW_EDGES):
            edge_checkpoint = index

    pll = len(moves)
    while pll > oll and moves[pll - 1]["move"].startswith("D"):
        pll -= 1
    last_layer = {
        "oll_pattern": _pattern(states[f2l], True),
        "pll_pattern": _pattern(states[oll], False),
        "edges_oriented_before_corners_after_move": edge_checkpoint,
    }
    return (cross, f2l, oll, pll, len(moves)), order, last_layer


def analyze(scramble, moves, duration):
    """Validate a solve and measure CFOP splits and gaps of at least 0.30 seconds.

    Args:
        scramble: Scramble string in white-up coordinates.
        moves: Canonical turn dictionaries with move, start and end in seconds.
        duration: Elapsed seconds including any final timer gap.

    Returns:
        Report with stages, pauses, pair order, last-layer patterns and turn rate.
    """
    duration = _time(duration)
    if duration == 0:
        raise ValueError("Duration must be positive.")
    states = _replay(scramble, moves, duration)
    boundaries, order, last_layer = _milestones(states, moves)
    stages, pauses = [], []
    previous = 0
    clock = 0.0
    for name, boundary in zip(STAGES, boundaries):
        turns = moves[previous:boundary]
        stage_start = clock
        pause_seconds = 0.0
        for index, turn in enumerate(turns, previous + 1):
            gap = turn["start"] - clock
            if gap >= PAUSE_SECONDS - 1e-9:
                pauses.append({
                    "stage": name, "before_move": index, "start": clock,
                    "end": turn["start"], "duration": gap,
                })
                pause_seconds += gap
            clock = turn["end"]
        stages.append({
            "name": name, "start": stage_start, "end": clock, "duration": clock - stage_start,
            "move_count": len(turns), "algorithm": " ".join(turn["move"] for turn in turns),
            "turn_seconds": sum(turn["end"] - turn["start"] for turn in turns),
            "pause_seconds": pause_seconds,
        })
        previous = boundary
    return {
        "duration": duration, "move_count": len(moves), "tps": len(moves) / duration,
        "stages": stages, "pauses": pauses, "finish_gap": duration - clock,
        "f2l_order": order, "last_layer": last_layer,
    }


def habits(analyses):
    """Group observed stage timings, first pairs and last-layer algorithms across solves.

    Args:
        analyses: List of validated analysis reports.

    Returns:
        Summary dictionary containing only the count when no solves are supplied.
    """
    if not analyses:
        return {"solve_count": 0}
    stage_summary = {}
    for name in STAGES:
        samples = [stage for solve in analyses for stage in solve["stages"] if stage["name"] == name]
        stage_summary[name] = {
            "median_" + key: median(stage[key] for stage in samples)
            for key in ("duration", "move_count", "turn_seconds", "pause_seconds")
        }
        stage_summary[name]["solves_with_pause"] = sum(stage["pause_seconds"] > 0 for stage in samples)
        stage_summary[name]["zero_move_count"] = sum(stage["move_count"] == 0 for stage in samples)
    first_pairs = Counter()
    looks_by_pattern = defaultdict(Counter)
    algorithms = {name: defaultdict(Counter) for name in ("oll", "pll")}
    for solve in analyses:
        layer = solve["last_layer"]
        if "reviewed_looks" in layer:
            looks_by_pattern[layer["oll_pattern"]][str(layer["reviewed_looks"])] += 1
        cross_moves = solve["stages"][0]["move_count"]
        for event in solve["f2l_order"]:
            if event["after_move"] > cross_moves:
                first_pairs["+".join(event["slots"])] += 1
                break
        for stage in solve["stages"]:
            name = stage["name"]
            if name in algorithms:
                pattern = solve["last_layer"][name + "_pattern"]
                algorithms[name][pattern][stage["algorithm"]] += 1
    return {
        "solve_count": len(analyses),
        "median_duration": median(solve["duration"] for solve in analyses),
        "median_tps": median(solve["tps"] for solve in analyses),
        "median_pauses": median(len(solve["pauses"]) for solve in analyses),
        "stages": stage_summary, "first_new_slots_after_cross": dict(first_pairs),
        "reviewed_oll_looks_by_pattern": {key: dict(counts) for key, counts in looks_by_pattern.items()},
        "algorithms_by_pattern": {
            name: {key: dict(counts) for key, counts in patterns.items()}
            for name, patterns in algorithms.items()
        },
    }
