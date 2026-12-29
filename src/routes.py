"""Generate legal white-cross CFOP choices in the original scramble frame."""

from collections import deque
from functools import lru_cache

from .main import (FACE_NORMALS, MOVE_NAMES, cross_code, cross_distances,
                  geometry, parse_scramble)


def inverse(sequence):
    """Reverse the order of turns and invert each turn.

    Args:
        sequence: Ordered sequence of move IDs.

    Returns:
        Tuple of move IDs that undoes the sequence.
    """
    # Each face's move IDs are ordered clockwise, double, counterclockwise.
    return tuple(m + (2, 0, -2)[m % 3] for m in reversed(sequence))


@lru_cache(maxsize=512)
def permutation(sequence):
    """Compute and cache the combined effect of a turn sequence.

    Args:
        sequence: Hashable tuple of move IDs.

    Returns:
        List mapping original sticker IDs to destination indices.
    """
    return geometry().locations(sequence)


def apply(state, sequence):
    """Move all supplied sticker positions through a common permutation.

    Args:
        state: Full cube or subset of sticker positions.
        sequence: Move IDs to apply in order.

    Returns:
        Tuple of updated positions in input order.
    """
    perm = permutation(tuple(sequence))
    return tuple(perm[i] for i in state)


@lru_cache(maxsize=1)
def pieces():
    """Identify representative F2L stickers and the yellow face.

    Args:
        None.

    Returns:
        Cached pair of slot sticker pairs and yellow sticker IDs.
    """
    cube = geometry()
    slots = tuple((corner[0], edge[0]) for corner, edge in cube.f2l_slots)
    yellow = tuple(i for i, (_, normal) in enumerate(cube.stickers)
                   if normal == FACE_NORMALS["D"])
    return slots, yellow


def cross_choices(state):
    """Find turns that shorten the optimal white cross by one move.

    Args:
        state: Current sticker positions indexed by original sticker ID.

    Returns:
        List of single-move tuples, empty for an already solved cross.
    """
    cube = geometry()
    indices = {s: i for i, s in enumerate(cube.edge_stickers)}
    distances = cross_distances()
    cross = tuple(indices[state[s]] for s in cube.white_edges)
    distance = distances[cross_code(cross)]
    if not distance:
        return []
    return [(m,) for m, perm in enumerate(cube.edge_moves)
            if distances[cross_code(tuple(perm[i] for i in cross))] == distance - 1]


def bottom(algorithm):
    """Translate a white-down algorithm through an x2 rotation into scramble coordinates.

    Args:
        algorithm: Outer-face algorithm string written with white down.

    Returns:
        Tuple of canonical move IDs.
    """
    # Standard algorithms written with white down, after an x2 rotation.
    return tuple(parse_scramble(algorithm.translate(str.maketrans("UDFB", "DUBF"))))


AUF = tuple(bottom(move) for move in ("U", "U2", "U'"))
INSERTIONS = AUF + tuple(
    (turn,) + auf + inverse((turn,))
    for face in "FRBL" for turn in parse_scramble(face + " " + face + "'")
    for auf in AUF
)


def generators(*algs):
    """Expand last-layer algorithms into search transitions.

    Args:
        *algs: White-down algorithm strings.

    Returns:
        Tuple of adjustment turns, input sequences and their inverses.
    """
    moves = [bottom(alg) for alg in algs]
    return AUF + tuple(moves) + tuple(inverse(alg) for alg in moves)


OLL = generators("F R U R' U' F'", "R U R' U R U2 R'")
PLL = generators("R U R' U' R' F R2 U' R' U' R U R' F'",
                 "R U' R U R U R U' R' U' R2")


def key_for(stage, locations):
    """Normalize sticker locations for the appropriate search table.

    Args:
        stage: Slot index, oll or pll.
        locations: Iterable of sticker positions.

    Returns:
        Sorted tuple for OLL or ordered tuple for other stages.
    """
    return tuple(sorted(locations)) if stage == "oll" else tuple(locations)


@lru_cache(maxsize=40)
def table(stage, locked=()):
    """Search backward from the solved stage using legal move groups.

    Args:
        stage: F2L slot index, oll or pll.
        locked: Tuple of completed slot indices to preserve during F2L.

    Returns:
        Cached mapping from stage keys to solving move sequences.
    """
    slots, yellow = pieces()
    if stage in ("oll", "pll"):
        macros = OLL if stage == "oll" else PLL
        goal = yellow
    else:
        fixed = tuple(s for i in locked for s in slots[i])
        macros = tuple(seq for seq in INSERTIONS if apply(fixed, seq) == fixed)
        goal = slots[stage]
    goal = key_for(stage, goal)
    paths = {goal: ()}
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        for seq in macros:
            previous = key_for(stage, apply(current, seq))
            if previous not in paths:
                paths[previous] = inverse(seq) + paths[current]
                queue.append(previous)
    return paths


def locked_slots(state):
    """Find F2L pairs whose representative stickers are home.

    Args:
        state: Sticker positions indexed by original sticker ID.

    Returns:
        Tuple of solved slot indices.
    """
    return tuple(i for i, slot in enumerate(pieces()[0])
                 if all(state[s] == s for s in slot))


def pair_choices(state):
    """Look up insertions that preserve the currently solved slots.

    Args:
        state: Cube positions after completing the white cross.

    Returns:
        One move sequence per unsolved slot in slot order.
    """
    locked = locked_slots(state)
    return [table(i, locked)[tuple(state[s] for s in slot)]
            for i, slot in enumerate(pieces()[0]) if i not in locked]


def last_key(state, stage):
    """Extract the yellow stickers for last-layer lookup.

    Args:
        state: Current cube sticker positions.
        stage: Either oll or pll.

    Returns:
        Stage key encoding orientation or permutation.
    """
    return key_for(stage, (state[i] for i in pieces()[1]))


def last_choices(state, stage, learned):
    """Combine last-layer setups with generated and previously observed algorithms.

    Args:
        state: Current cube sticker positions.
        stage: Either oll or pll.
        learned: Stage and case mapping to observed move sequences.

    Returns:
        Distinct move tuples sorted by length and move IDs, empty for a skip.
    """
    paths = table(stage)
    key = last_key(state, stage)
    if not paths[key]:
        return []
    options = set()
    for setup in ((),) + AUF:
        case = last_key(apply(state, setup), stage)
        options.add(setup + paths[case])
        for alg in learned[stage].get(case, ()):
            options.add(setup + tuple(alg))
    return sorted(options, key=lambda seq: (len(seq), seq))


def collect_algorithms(states, moves, learned):
    """Locate F2L and OLL boundaries and store observed last-layer sequences in place.

    Args:
        states: Replay states including the initial scramble.
        moves: Move IDs connecting adjacent states.
        learned: Mutable dictionary with oll and pll case maps.

    Returns:
        None.
    """
    # Use the first completed F2L and subsequent OLL boundaries, skips included.
    start = None
    for i, state in enumerate(states):
        if len(locked_slots(state)) != 4 or any(state[s] != s for s in geometry().white_edges):
            continue
        if start is None:
            start = i
        if last_key(state, "oll") == pieces()[1]:
            for stage, left, right in (("oll", start, i), ("pll", i, len(moves))):
                if right > left:
                    case = last_key(states[left], stage)
                    learned[stage].setdefault(case, set()).add(tuple(moves[left:right]))
            return
