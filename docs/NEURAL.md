# Training and interpreting predictions

Supply one chronological history followed by newer, reviewed recordings. If a solve appears in both sources, remove the duplicate from the history first. Every recording contributes a total time, a sequence of choices and a timing trace. Retraining rebuilds both networks and atomically replaces the checkpoint. The saved pace reflects the last training run.

## Timing

The timing network takes 14 cube features and four pace summaries computed from earlier times. Two hidden layers predict the change in log seconds from the training median. The reported estimate describes a typical completed solve. A state already solved returns zero.

The first 80% of solves train an evaluation model and set its feature scaling. The last 20% test it in order. Earlier test times update the pace features for later test rows. The comparison uses the median log time over the preceding 12 solves. The older ridge evaluation in main.py uses a different pace model and refitting protocol. After evaluation all rows train the saved network.

## Turn learning and solution search

The turn network sees the cube colors and previous turn before each move. It learns a distribution over 18 outer turns plus two durations in seconds, the gap before the move and the turn itself. Its evaluation splits by whole solve. Next-move accuracy assumes the real prefix is available. Exact sequence agreement requires separate prospective testing. With only one recording the model fits that example and omits turn validation metrics.

The solution generator works in the original white U, green F frame. It chooses among shortest white-cross continuations. For F2L it searches insertion sequences that preserve completed slots. Last-layer tables cover 216 orientation patterns and 288 permutations including final adjustments. Reviewed OLL and PLL sequences become additional candidates for matching cases. The generator verifies that the final state is solved.

Before any recordings, the generator favors short candidates with deterministic tie breaking. Once a policy exists, it ranks candidates by average predicted log probability with a 0.04 penalty per turn. Search is greedy. It can miss preferred longer crosses, unconventional insertions or deliberate temporary pair breaks. A valid solution may differ substantially from the one you would use.

Per-turn estimates are conditional on the candidate prefix. They exclude any time after the final turn. The separate total-time network uses the scramble and historical pace, so the per-turn estimates need not sum to its prediction.
