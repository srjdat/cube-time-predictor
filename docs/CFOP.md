# Reading your CFOP report

`cfop.analyze(scramble, moves, duration)` replays one solve. Use the original white-up, green-front scramble frame throughout. If you turn the cube over to put white underneath, the yellow face still maps to D in the file. Translate physical regrips to that fixed frame before submitting turns. A half-turn counts as one turn.

Each move has a canonical outer-face `move` such as `R'`, a `start`, and an `end` in seconds from the timer start. Times must be finite, ordered and nonoverlapping, with positive turn lengths inside the total duration. The replay must finish solved. A successful replay can still differ from the turns performed on camera, especially when turns cancel. Check the video before treating a sequence as training data.

## Timeline

Each stage ends at its first observable milestone in the replay. Measurements include the scramble state at move zero. A stage already completed at the previous boundary gets zero moves and zero seconds.

| Stage | End condition |
| --- | --- |
| cross | All four white edges match their centers |
| f2l | Cross and all four white corner and middle edge slots are solved |
| oll | F2L is complete and the yellow face is oriented |
| pll | The solve has reached its final uninterrupted run of D turns, or is solved if there is no final adjustment |
| auf | Last recorded turn ends |

The `stages` entries give the stage name, start, end, duration, move count, algorithm in canonical notation, seconds spent turning, and seconds in pauses. Each gap belongs to the stage of the upcoming move. Gaps of at least 0.30 seconds appear in `pauses`, including any initial wait. Shorter gaps still contribute to stage duration. `before_move` counts from 1. `finish_gap` measures time after the last turn separately. Overall `tps` uses the entire supplied duration.

`f2l_order` groups slots by the first move count at which each appears solved with the cross intact. Slots on the same move stay together. For example, RB is the right-back slot in the original scramble frame. Slots solved at cross completion count as already present. A slot that is later broken and repaired retains its first appearance. Early accidental milestones can shift the inferred splits.

`last_layer` includes a fingerprint for the yellow sticker positions at F2L completion and one for the permutation at OLL completion. Fingerprints group equivalent D setups and ignore absolute side color names for PLL. They are internal pattern identifiers. `edges_oriented_before_corners_after_move` gives the first move count at which F2L is complete and yellow edges are oriented while corners still need orientation, or null. An intermediate checkpoint can occur within a single algorithm. Use video review to distinguish deliberate two-look OLL from a coincidental checkpoint.

## Across solves

`cfop.habits(analyses)` summarizes median duration, turns per second and pause counts. Each stage includes medians across all solves, including skips, and counts of solves with pauses or zero moves. First new slots exclude slots present at cross completion. Algorithm counts group exact turn sequences by last-layer pattern, with an empty string for a skip. Different setup moves produce distinct sequences. These observations describe recorded turns and gaps. Camera occlusion, finger choice, recognition and planning can all affect gaps.
