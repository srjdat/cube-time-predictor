# IMPORTANT 
This is entirely written by LLMs, there may be issues with the code, docs, or data. This project is purely for fun and should not be used with any serious intent. If there are bugs let me know and I will get Codex/Claude to work on them. 

# Personal Rubik's cube predictor

Licensed under the [MIT License](LICENSE).

The local pipeline records or imports a solve, proposes timed turns, checks your corrections against the scramble, summarizes CFOP habits and trains PyTorch models. See the [project plan](docs/PLAN.md), [camera setup](docs/VISION.md), [CFOP report](docs/CFOP.md) and [network design](docs/NEURAL.md).

## Project layout

| Directory | Contents |
| --- | --- |
| [src/](src/) | Cube simulation, video processing, CFOP analysis, training and prediction |
| [tests/](tests/) | Unit tests and the synthetic video integration test |
| [docs/](docs/) | Project plan, camera guide, CFOP metrics and network design |
| [data/](data/) | Historical csTimer CSV and JSON exports |
| `models/` | Locally trained checkpoints |
| `recordings/` | Local videos, calibration files and reviewed solves |

Run commands from the project root. The `pipeline.py` and `main.py` launchers call the corresponding modules in `src/`.

## Start here

Use Python 3.9–3.12 with a desktop display for the camera controls. In this workspace the dependencies are installed in `venv`. For a fresh checkout, run the first three lines. Use the last two to train and predict.

```sh
python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt
venv/bin/python pipeline.py train
venv/bin/python pipeline.py predict --scramble "R2 F' L2 U2 B R D' F2 U L' B2 U2 R' D F L2 D2 B' R U'"
```

Training defaults to the December 29 session CSV when available and otherwise uses `data/solves.json`. Override with `train --history path/to/session.csv`. Use a single history ending before your video collection starts. The CLI checks for repeated scramble and time pairs at hundredth precision. Training appends accepted recordings ordered by file modification time at capture or import. Correct `recorded_at` (Unix seconds) in the draft if an imported file has lost its original date.

The local checkpoint is `models/personal.pt`. Before you accept any recordings the model estimates time from your historical data and supplies a generic CFOP solution. Training again after acceptance fits the turn policy and timing heads. Each prediction replays the solution to check that it solves the scramble. All turns use the original **white U, green F** coordinates, including after regrips.

## Record your first solve

Apply the exact scramble shown in the command. Position the camera using [the camera guide](docs/VISION.md). Frame the cube before starting. Press Space to begin after inspection, Space again when solved, or Escape to cancel. Select another webcam with `--camera 1`. The recording uses a 60 fps time base and repeats frames when the webcam delivers fewer. The full clip duration becomes the training time, so trim inspection and unrelated footage before importing outside clips.

```sh
venv/bin/python pipeline.py record --scramble "R2 F' L2 U2 B R D' F2 U L' B2 U2 R' D F L2 D2 B' R U'"
```

Copy the printed folder path into the variable below. On the first recording the pipeline measures motion pauses. Calibrating on the clip enables move recognition. Use `--track` for small translations or omit it for fixed sampling.

```sh
solve=recordings/solve-REPLACE_ME
venv/bin/python pipeline.py calibrate "$solve/solve.mp4" recordings/camera.json --track
venv/bin/python pipeline.py analyze "$solve" --calibration recordings/camera.json
venv/bin/python pipeline.py review "$solve"
```

For later solves with the same setup, add `--calibration recordings/camera.json` to `record`. For an existing clip, use `import path/to/clip.mp4 --scramble "..." --calibration recordings/camera.json` after `pipeline.py`. Each run saves a local copy. Keep one solve per clip. Reanalysis updates `observations.json` and populates a draft only when its move list is empty.

## Review and learn

Use A/D to step one frame, J/L to jump half a second, X to remove the nearest turn. Press S at the start and E at the end of a turn, then type the face letter and Space, 2 or apostrophe. Q closes review. Edits save immediately. You can also edit `draft.json` directly. Check the moves against the video even if the proposed sequence solves the cube.

```sh
venv/bin/python pipeline.py accept "$solve"
venv/bin/python pipeline.py habits
venv/bin/python pipeline.py train
venv/bin/python -m unittest discover -v
```

Add `--oll-looks 1` or `--oll-looks 2` to acceptance when you remember the strategy. The habits report counts those labels per OLL pattern. Leave it unspecified when uncertain. Acceptance checks timestamps and solved replay and prints the stage report. Changing an accepted draft requires fresh acceptance. To withdraw a solve, move its folder outside `recordings` and retrain. Unaccepted clips stay out of training. A separate library can be selected with `pipeline.py --library PATH` before the command, and an alternate checkpoint with `--model PATH` after train or predict.

## Original ridge predictor

The original predictor reads `data/solves.json` by default and uses the Python 3.9+ standard library.

### Run

```sh
python3 main.py
```

Paste a 3x3 scramble when prompted. Type `quit` to exit. Apply scrambles with **white on top and green in front**. Turn the cube to your normal solving orientation afterward.

Or predict once:

```sh
python3 main.py --scramble "R2 F' L2 U2 B R D' F2 U L' B2 U2 R' D F L2 D2 B' R U'"
```

### Recent solves and range settings

- Every completed full solve in the data trains the final model.
- Each of the most recent **12 completed solves has 10 times the weight** of an older solve. This is individual weighting, not a trimmed WCA average of 12.
- The default range is **1 second wide**, centered on the model's calibrated typical-time estimate. You can choose any width from 1 to 2 seconds. This is a requested estimate band, not an 80% prediction interval.
- The original DNF remains in the data file but does not train a finite finishing-time prediction. F2L and PLL practice sessions are excluded.
- Predictions do not record new solves. Import a newer export to update the history.

Change the recent weight or range width:

```sh
python3 main.py --recent-weight 20 --range-width 1.5
```

Use a newer csTimer backup or main-session CSV:

```sh
python3 main.py --data "/path/to/cstimer_backup.txt" --session 1
python3 main.py --data "/path/to/main_session.csv"
```

JSON/.txt exports preserve millisecond precision; session CSV exports may round or truncate it. For CSV input, the file's row order is the solve order. Supply full 3x3 solves rather than a practice session.

### What the program learns

The script simulates the scrambled cube and extracts white-cross and F2L features. An exact cross lookup finds the shortest white cross in face turns, counting a half-turn as one move. This describes the cube; it does not assume that you choose the shortest cross solution. The model also uses pace summaries based strictly on earlier solves, including the previous 12.

A regularized, weighted linear model predicts log time. The weighted median of chronological prediction errors calibrates the typical estimate, with the latest 12 errors also receiving extra weight. The requested 1-2 second range is centered on that estimate. Backtesting measures how often this narrower band contains the actual time; choosing a narrower display does not improve the underlying model's accuracy. It never assumes that it knows your eventual OLL or PLL case from the scramble.

### Validation

```sh
python3 main.py --evaluate
```

The first 60% of completed solves initialize training. The next 20% build out-of-sample error calibration, and the final 20% measure performance. Before each evaluated solve, the model is fitted using only earlier results. Earlier evaluation outcomes become history for later predictions, matching repeated use with updated data. The final deployed model is then fitted to **all** completed solves.

With the included JSON and --range-width 2, the latest 585 completed solves produced:

| Model | Observed coverage | Average interval width | Typical-time mean absolute error |
| --- | ---: | ---: | ---: |
| Scramble + pace | 43.2% | 2.00 seconds | 1.46 seconds |
| Pace only | 41.9% | 2.00 seconds | 1.49 seconds |

With `--range-width 1`, the scramble model's ranges covered 22.4% of these completed solves. The former, wider 80% intervals are no longer the default or an accuracy claim for these narrow ranges. The `--range-width` setting replaces `--coverage`.

The improvement from scramble features is small. These results are a historical check, not evidence that a specific future scramble's interval will be accurate. Unusually easy or unusual cube states have less relevant training data. Changes in your methods, cube, or conditions can change the time distribution.

Source data: your October 21, 2026 csTimer JSON export, session 1, containing 2,924 records (2,923 completed solves and one DNF). `data/solves.json` preserves those records while omitting practice sessions and application settings.

Scramble orientation follows [WCA regulation 4d1](https://www.worldcubeassociation.org/regulations/). The estimator uses [weighted ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), implemented with the Python standard library.
