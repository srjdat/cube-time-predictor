# Personal Rubik's cube time predictor

Keep `main.py` and `solves.json` together. Requires Python 3.9 or newer; no extra packages are needed.

## Run

```sh
python3 main.py
```

Paste a 3x3 scramble when prompted. Type `quit` to exit. Apply scrambles with **white on top and green in front**. Turn the cube to your normal solving orientation afterward.

Or predict once:

```sh
python3 main.py --scramble "R2 F' L2 U2 B R D' F2 U L' B2 U2 R' D F L2 D2 B' R U'"
```

## Recent solves and range settings

- Every completed full solve in the data trains the final model.
- Each of the most recent **12 completed solves has 10 times the weight** of an older solve. This is individual weighting, not a trimmed WCA average of 12.
- The default range is **2 seconds wide**, centered on the model's calibrated typical-time estimate. You can choose any width from 1 to 2 seconds. This is a requested estimate band, not an 80% prediction interval.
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

## What the program learns

The script simulates the scrambled cube and extracts white-cross and F2L features. An exact cross lookup finds the shortest white cross in face turns, counting a half-turn as one move. This describes the cube; it does not assume that you choose the shortest cross solution. The model also uses pace summaries based strictly on earlier solves, including the previous 12.

A regularized, weighted linear model predicts log time. The weighted median of chronological prediction errors calibrates the typical estimate, with the latest 12 errors also receiving extra weight. The requested 1-2 second range is centered on that estimate. Backtesting measures how often this narrower band contains the actual time; choosing a narrower display does not improve the underlying model's accuracy. It never assumes that it knows your eventual OLL or PLL case from the scramble.

## Validation

```sh
python3 main.py --evaluate
```

The first 60% of completed solves initialize training. The next 20% build out-of-sample error calibration, and the final 20% measure performance. Before each evaluated solve, the model is fitted using only earlier results. Earlier evaluation outcomes become history for later predictions, matching repeated use with updated data. The final deployed model is then fitted to **all** completed solves.

With the included data and default settings, the latest 585 completed solves produced:

| Model | Observed coverage | Average interval width | Typical-time mean absolute error |
| --- | ---: | ---: | ---: |
| Scramble + pace | 43.2% | 2.00 seconds | 1.46 seconds |
| Pace only | 41.9% | 2.00 seconds | 1.49 seconds |

With `--range-width 1`, the scramble model's ranges covered 22.4% of these completed solves. The former, wider 80% intervals are no longer the default or an accuracy claim for these narrow ranges. The `--range-width` setting replaces `--coverage`.

The improvement from scramble features is small. These results are a historical check, not evidence that a specific future scramble's interval will be accurate. Unusually easy or unusual cube states have less relevant training data. Changes in your methods, cube, or conditions can change the time distribution.

Source data: your October 21, 2026 csTimer JSON export, session 1, containing 2,924 records (2,923 completed solves and one DNF). `solves.json` preserves those records while omitting practice sessions and application settings.

Scramble orientation follows [WCA regulation 4d1](https://www.worldcubeassociation.org/regulations/). The estimator uses [weighted ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), implemented with the Python standard library.
