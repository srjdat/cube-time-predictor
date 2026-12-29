#!/usr/bin/env python3
"""Personal CFOP time ranges. Python 3.9+, standard library only.

Run: python3 main.py
     python3 main.py --scramble "R U R' U' F2"
     python3 main.py --evaluate

All completed full solves train a weighted ridge regression on log seconds.
The latest 12 completed solves receive 10x weight by default. The estimated
range is 2 seconds wide by default, configurable from 1 to 2 seconds.
Chronological errors calibrate its center; backtesting measures its coverage.
The chosen width is not a guarantee that your time will fall inside the range.

Scrambling orientation: white U, green F (WCA regulation 4d1).
https://www.worldcubeassociation.org/regulations/
Weighted ridge background:
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
No external libraries or downloaded models are needed.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path


RECENT_COUNT = 12
FACE_NORMALS = {
    "U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
    "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1),
}
MOVE_NAMES = tuple(f + s for f in FACE_NORMALS for s in ("", "2", "'"))
MOVE_IDS = {move: i for i, move in enumerate(MOVE_NAMES)}


def parse_scramble(text):
    """Accept spaced or compact standard 3x3 outer-face notation."""
    text = text.strip().replace("\u2019", "'").replace("\u2032", "'")
    if not text:
        raise ValueError("Enter a scramble, for example: R U2 F' L2 D B2")
    # R2' has the same meaning as R2.
    text = re.sub(r"([URFDLB]2)'", r"\1", text)
    tokens = re.findall(r"[URFDLB](?:2|')?", text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError("Use only U, R, F, D, L, B, optionally followed by 2 or '.")
    return [MOVE_IDS[t] for t in tokens]


def rotate(v, axis, turns):
    """Right-hand positive 90-degree rotations in x/right,y/up,z/front."""
    x, y, z = v
    for _ in range(turns % 4):
        if axis == 0:
            y, z = -z, y
        elif axis == 1:
            x, z = z, -x
        else:
            x, y = -y, x
    return x, y, z


class CubeGeometry:
    """Generate sticker permutations geometrically, without a solver package."""

    def __init__(self):
        self.stickers = []
        for normal in FACE_NORMALS.values():
            axis = next(i for i, n in enumerate(normal) if n)
            for pos in product((-1, 0, 1), repeat=3):
                if pos[axis] == normal[axis]:
                    self.stickers.append((pos, normal))
        index = {s: i for i, s in enumerate(self.stickers)}
        self.moves = []
        for name in MOVE_NAMES:
            normal = FACE_NORMALS[name[0]]
            axis = next(i for i, n in enumerate(normal) if n)
            sign = normal[axis]
            amount = 2 if name.endswith("2") else 3 if name.endswith("'") else 1
            turns = -sign * amount  # Clockwise viewed from outside the face.
            perm = []
            for pos, sticker_normal in self.stickers:
                dest = (rotate(pos, axis, turns), rotate(sticker_normal, axis, turns))
                perm.append(index[dest] if pos[axis] == sign else index[(pos, sticker_normal)])
            self.moves.append(perm)
        groups = defaultdict(list)
        for i, (pos, _) in enumerate(self.stickers):
            groups[pos].append(i)
        self.pieces = dict(groups)
        self.edges = [g for g in groups.values() if len(g) == 2]
        self.corners = [g for g in groups.values() if len(g) == 3]
        self.edge_stickers = sorted(i for g in self.edges for i in g)
        edge_index = {s: i for i, s in enumerate(self.edge_stickers)}
        self.edge_moves = [
            [edge_index[perm[i]] for i in self.edge_stickers] for perm in self.moves
        ]
        white = FACE_NORMALS["U"]
        self.white_edges = [
            i for i in self.edge_stickers if self.stickers[i][1] == white
        ]
        self.cross_goal = tuple(edge_index[i] for i in self.white_edges)
        self.f2l_slots = []
        for x, z in product((-1, 1), repeat=2):
            self.f2l_slots.append((groups[(x, 1, z)], groups[(x, 0, z)]))

    def locations(self, moves):
        # locations[source sticker] = current sticker position.
        locations = list(range(54))
        for move in moves:
            perm = self.moves[move]
            locations = [perm[i] for i in locations]
        return locations


@lru_cache(maxsize=1)
def geometry():
    return CubeGeometry()


def cross_code(locations):
    a, b, c, d = locations
    return ((a * 24 + b) * 24 + c) * 24 + d


@lru_cache(maxsize=1)
def cross_distances():
    """Exact shortest white-cross distances in the face-turn metric.

    Four labeled edges have 12*11*10*9*2**4 = 190,080 legal states.
    A turn and a half-turn each cost one move. The initial white face is U;
    turning the whole cube to put white underneath does not change distances.
    """
    g = geometry()
    distances = bytearray([255]) * (24 ** 4)
    goal = cross_code(g.cross_goal)
    distances[goal] = 0
    queue = deque([goal])
    while queue:
        code = queue.popleft()
        a, rest = divmod(code, 24 ** 3)
        b, rest = divmod(rest, 24 ** 2)
        c, d = divmod(rest, 24)
        distance = distances[code] + 1
        for move in g.edge_moves:
            next_code = ((move[a] * 24 + move[b]) * 24 + move[c]) * 24 + move[d]
            if distances[next_code] == 255:
                distances[next_code] = distance
                queue.append(next_code)
    if sum(d != 255 for d in distances) != 190080:
        raise RuntimeError("The white-cross move table failed its consistency check.")
    return distances


FEATURE_NAMES = (
    "cross_moves", "cross_moves_squared", "cross_edges_solved",
    "white_edges_on_top", "white_edges_on_bottom", "white_stickers_facing_up",
    "connected_f2l_pairs", "solved_f2l_edges", "solved_f2l_corners",
    "solved_f2l_slots", "white_corners_on_top", "white_corners_on_bottom",
    "all_solved_edges", "all_solved_corners",
)
FEATURE_SCALES = (8, 64, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 12, 8)


@lru_cache(maxsize=12000)
def cube_features(scramble):
    g = geometry()
    loc = g.locations(parse_scramble(scramble))
    edge_index = {s: i for i, s in enumerate(g.edge_stickers)}
    cross = tuple(edge_index[loc[s]] for s in g.white_edges)
    distance = cross_distances()[cross_code(cross)]
    white_positions = [g.stickers[loc[s]] for s in g.white_edges]

    def solved(piece):
        return all(loc[s] == s for s in piece)

    paired = solved_edges = solved_corners = solved_slots = 0
    corners_top = corners_bottom = 0
    for corner, edge in g.f2l_slots:
        cp = g.stickers[loc[corner[0]]][0]
        ep = g.stickers[loc[edge[0]]][0]
        corner_normals = {g.stickers[s][1]: g.stickers[loc[s]][1] for s in corner}
        edge_normals = {g.stickers[s][1]: g.stickers[loc[s]][1] for s in edge}
        adjacent = sum(abs(a - b) for a, b in zip(cp, ep)) == 1
        paired += adjacent and all(corner_normals[n] == v for n, v in edge_normals.items())
        sc, se = solved(corner), solved(edge)
        solved_corners += sc
        solved_edges += se
        solved_slots += sc and se
        corners_top += cp[1] == 1
        corners_bottom += cp[1] == -1
    return (
        distance, distance ** 2, sum(a == b for a, b in zip(cross, g.cross_goal)),
        sum(p[1] == 1 for p, n in white_positions),
        sum(p[1] == -1 for p, n in white_positions),
        sum(n == FACE_NORMALS["U"] for p, n in white_positions),
        paired, solved_edges, solved_corners, solved_slots, corners_top, corners_bottom,
        sum(solved(e) for e in g.edges), sum(solved(c) for c in g.corners),
    )


@dataclass
class Solve:
    scramble: str
    seconds: float
    timestamp: float


def read_solves(path, session=1):
    """Read a csTimer JSON backup (including .txt) or a session CSV."""
    solves, dnfs = [], 0
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        for i, row in enumerate(rows, 1):
            try:
                text = row["Time"].strip()
                if text.upper().startswith("DNF"):
                    dnfs += 1
                    continue
                # csTimer CSV's Time already includes a displayed +2 penalty.
                parts = text.rstrip("+").split(":")
                seconds = sum(float(p) * 60 ** j for j, p in enumerate(reversed(parts)))
                solves.append(Solve(row["Scramble"], seconds, float(i)))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid CSV record {i}: {exc}") from exc
    else:
        with path.open(encoding="utf-8-sig") as f:
            data = json.load(f)
        records = data.get(f"session{session}") if isinstance(data, dict) else data
        if not isinstance(records, list):
            raise ValueError(f"No session{session} solve list was found in this export.")
        for i, record in enumerate(records, 1):
            try:
                penalty, milliseconds = record[0][:2]
                if penalty == -1:
                    dnfs += 1
                    continue
                if penalty not in (0, 2000):
                    raise ValueError(f"unsupported penalty {penalty}")
                solves.append(Solve(record[1], (milliseconds + penalty) / 1000, float(record[3])))
            except (TypeError, IndexError, ValueError) as exc:
                raise ValueError(f"Invalid JSON record {i}: {exc}") from exc
    solves.sort(key=lambda s: s.timestamp)
    if len(solves) < 100:
        raise ValueError("At least 100 completed full 3x3 solves are needed for calibration.")
    for i, solve in enumerate(solves, 1):
        if not math.isfinite(solve.seconds) or solve.seconds <= 0:
            raise ValueError(f"Solve {i} has an invalid time.")
        if not math.isfinite(solve.timestamp):
            raise ValueError(f"Solve {i} has an invalid date.")
        try:
            parse_scramble(solve.scramble)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Solve {i} has an invalid 3x3 scramble: {exc}") from exc
    return solves, dnfs


class PaceHistory:
    """Features for solve i use only observed times strictly before solve i."""

    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.last12 = deque(maxlen=12)
        self.last100 = deque(maxlen=100)

    def features(self):
        cold_start = math.log(15.0)
        overall = self.total / self.count if self.count else cold_start
        recent = sum(self.last12) / len(self.last12) if self.last12 else overall
        last100 = sum(self.last100) / len(self.last100) if self.last100 else overall
        ordered = sorted(self.last12)
        median = ((ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2
                  if ordered else overall)
        return [(v - cold_start) / 0.25 for v in (recent, median, last100, overall)]

    def add(self, log_seconds):
        self.count += 1
        self.total += log_seconds
        self.last12.append(log_seconds)
        self.last100.append(log_seconds)


def feature_vector(raw_cube_features, history):
    return [1.0] + [v / scale for v, scale in zip(raw_cube_features, FEATURE_SCALES)] + history.features()


def solve_linear(matrix, target):
    """Gaussian elimination with partial pivoting, for a small ridge system."""
    n = len(target)
    a = [row[:] + [value] for row, value in zip(matrix, target)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        a[k], a[pivot] = a[pivot], a[k]
        if abs(a[k][k]) < 1e-12:
            raise ValueError("Could not fit the model: singular regression system.")
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            for j in range(k + 1, n + 1):
                a[i][j] -= factor * a[k][j]
    result = [0.0] * n
    for i in reversed(range(n)):
        result[i] = (a[i][n] - sum(a[i][j] * result[j] for j in range(i + 1, n))) / a[i][i]
    return result


class WeightedRidge:
    """All observations have weight 1; the most recent 12 have extra weight.

    Sufficient statistics permit an exact refit before every backtest solve.
    The objective is weighted mean squared log error + alpha * ||slopes||^2.
    The intercept is not penalized. No observations are downsampled.
    """

    def __init__(self, dimensions, recent_weight=10.0, alpha=0.002):
        self.d = dimensions
        self.recent_weight, self.alpha = recent_weight, alpha
        self.a = [[0.0] * dimensions for _ in range(dimensions)]
        self.b = [0.0] * dimensions
        self.recent = deque()
        self.n = 0

    def add(self, x, y):
        self.n += 1
        self.recent.append((x, y))
        if len(self.recent) > RECENT_COUNT:
            self.recent.popleft()
        for i in range(self.d):
            self.b[i] += x[i] * y
            for j in range(i, self.d):
                self.a[i][j] += x[i] * x[j]

    def coefficients(self):
        a = [row[:] for row in self.a]
        b = self.b[:]
        extra = self.recent_weight - 1
        for x, y in self.recent:
            for i in range(self.d):
                b[i] += extra * x[i] * y
                for j in range(i, self.d):
                    a[i][j] += extra * x[i] * x[j]
        total_weight = self.n + extra * len(self.recent)
        for i in range(self.d):
            if i:
                a[i][i] += self.alpha * total_weight
            for j in range(i):
                a[i][j] = a[j][i]
        return solve_linear(a, b)


def dot(x, coefficients):
    return sum(a * b for a, b in zip(x, coefficients))


def weighted_quantile(values, probability, recent_weight):
    """Inverse weighted empirical CDF; the final 12 errors get extra weight."""
    if not values:
        raise ValueError("No out-of-sample errors are available for the range.")
    cutoff = max(0, len(values) - RECENT_COUNT)
    ordered = sorted((v, recent_weight if i >= cutoff else 1.0) for i, v in enumerate(values))
    target = probability * sum(w for v, w in ordered)
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= target:
            return value
    return ordered[-1][0]


def interval(predicted_log, errors, range_width, recent_weight):
    """A requested 1-2 second band around the calibrated median prediction.

    Width is a user setting, not an asserted confidence level. Coverage is
    measured separately using earlier-only predictions in the backtest.
    """
    typical = math.exp(predicted_log + weighted_quantile(errors, 0.5, recent_weight))
    lo = max(0.01, typical - range_width / 2)
    return lo, typical, lo + range_width


def train(solves, recent_weight, alpha, range_width):
    """60% initial training, 20% calibration warmup, 20% chronological test.

    Each prediction is made before adding that solve to the training data or
    error calibration. Final models then include every completed solve.
    The test is a sequential evaluation: earlier test outcomes become history
    for later predictions, matching repeated real-world use of this program.
    """
    history = PaceHistory()
    model = WeightedRidge(1 + len(FEATURE_NAMES) + 4, recent_weight, alpha)
    baseline = WeightedRidge(5, recent_weight, alpha)
    errors, baseline_errors = [], []
    measurements, baseline_measurements = [], []
    calibration_start = max(30, int(len(solves) * 0.6))
    test_start = int(len(solves) * 0.8)
    for i, solve in enumerate(solves):
        x = feature_vector(cube_features(solve.scramble), history)
        bx = [1.0] + history.features()
        actual_log = math.log(solve.seconds)
        if i >= calibration_start:
            predicted = dot(x, model.coefficients())
            baseline_predicted = dot(bx, baseline.coefficients())
            if i >= test_start:
                for pred, errs, measures in (
                    (predicted, errors, measurements),
                    (baseline_predicted, baseline_errors, baseline_measurements),
                ):
                    lo, typical, hi = interval(pred, errs, range_width, recent_weight)
                    measures.append((lo <= solve.seconds <= hi, hi - lo, abs(typical - solve.seconds)))
            errors.append(actual_log - predicted)
            baseline_errors.append(actual_log - baseline_predicted)
        model.add(x, actual_log)
        baseline.add(bx, actual_log)
        history.add(actual_log)

    def summary(measures):
        return {
            "test_solves": len(measures),
            "coverage": sum(m[0] for m in measures) / len(measures),
            "mean_width_seconds": sum(m[1] for m in measures) / len(measures),
            "mean_absolute_error_seconds": sum(m[2] for m in measures) / len(measures),
        }

    return model.coefficients(), history, errors, summary(measurements), summary(baseline_measurements)


def default_data_path():
    here = Path(__file__).resolve().parent
    for candidate in (here / "solves.json", here / "outputs" / "solves.json"):
        if candidate.is_file():
            return candidate
    return here / "solves.json"


def print_prediction(scramble, coefficients, history, errors, range_width, recent_weight):
    raw = cube_features(scramble)
    predicted = dot(feature_vector(raw, history), coefficients)
    lo, typical, hi = interval(predicted, errors, range_width, recent_weight)
    print(f"\nEstimated range: {lo:.2f}\u2013{hi:.2f} seconds ({range_width:.2f}s wide)")
    print(f"Typical estimate: {typical:.2f} seconds")
    print(f"Shortest white cross: {raw[0]} moves | Existing F2L pairs: {raw[6]}")
    if raw[0] < 3:
        print("This is an unusually easy cross; the time estimate may extrapolate beyond the training examples.")
    print("Range is for a completed solve; it does not predict DNFs.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=default_data_path(), help="csTimer JSON/.txt or session CSV")
    parser.add_argument("--session", type=int, default=1, help="JSON session number (default: 1, full solves)")
    parser.add_argument("--scramble", help="Predict once; otherwise prompt repeatedly")
    parser.add_argument("--range-width", type=float, default=1.0, help="Total range width in seconds, from 1 to 2 (default: 2)")
    parser.add_argument("--recent-weight", type=float, default=10.0, help="Weight for each of the latest 12 completed solves (default: 10)")
    parser.add_argument("--alpha", type=float, default=0.002, help="Ridge regularization strength (default: 0.002)")
    parser.add_argument("--evaluate", action="store_true", help="Show chronological comparison against a pace-only model")
    args = parser.parse_args(argv)
    if not 1.0 <= args.range_width <= 2.0:
        parser.error("--range-width must be between 1 and 2 seconds")
    if not math.isfinite(args.recent_weight) or args.recent_weight < 1:
        parser.error("--recent-weight must be a finite number of at least 1")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be a positive finite number")
    if args.scramble is not None:
        try:
            parse_scramble(args.scramble)
        except ValueError as exc:
            parser.error(str(exc))
    try:
        solves, dnfs = read_solves(args.data, args.session)
        print(f"Loaded {len(solves):,} completed solves; {dnfs} DNF(s) excluded from finishing-time predictions.")
        print(f"Latest 12 completed solves: {args.recent_weight:g}x weight each; all older solves: 1x.")
        print("Analyzing white cross and fitting the model...")
        coefficients, history, errors, metrics, baseline_metrics = train(
            solves, args.recent_weight, args.alpha, args.range_width
        )
        print(f"Historical check: {metrics['coverage']:.1%} of completed solves fell inside "
              f"the {args.range_width:.2f}s-wide ranges.")
        print("Apply scrambles with white on top and green in front.")
        if args.evaluate:
            print(f"\nChronological evaluation: latest {metrics['test_solves']} completed solves.")
            for name, result in (("Scramble + pace", metrics), ("Pace only", baseline_metrics)):
                print(f"{name}: coverage {result['coverage']:.1%}; average width "
                      f"{result['mean_width_seconds']:.2f}s; typical-time MAE "
                      f"{result['mean_absolute_error_seconds']:.2f}s")
            print("Each prediction uses only earlier solves; earlier test outcomes inform later predictions.")
            if args.scramble is None:
                return 0
        if args.scramble is not None:
            print_prediction(args.scramble, coefficients, history, errors, args.range_width, args.recent_weight)
            return 0
        print("\nPaste a scramble, or type quit. Predictions do not add new solves to your history.")
        while True:
            try:
                text = input("\nScramble: ").strip()
            except EOFError:
                break
            if text.lower() in ("quit", "exit", "q"):
                break
            try:
                print_prediction(text, coefficients, history, errors, args.range_width, args.recent_weight)
            except ValueError as exc:
                print(f"Invalid scramble: {exc}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
