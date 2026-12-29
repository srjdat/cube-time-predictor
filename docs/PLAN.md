# Personal CFOP predictor

## Implemented and checked with historical and synthetic data

1. Preserve the chronological csTimer baseline. Use one historical source per run because the CSV and JSON overlap. Use white U and green F throughout replay.
2. Capture one solve per video with its scramble and clock. Support importing existing clips and reviewing them frame by frame.
3. Calibrate the visible sticker grid. Decode motion and compare sticker observations with legal cube transitions. Keep uncertain proposals separate from accepted labels.
4. Check every corrected turn and timestamp, replay to solved, and require explicit human review before including a sequence. Keep raw recordings for future relabeling.
5. Derive cross, pair order, OLL, PLL, AUF, gaps and stage timings. Aggregate repeated habits across accepted solves.
6. Fit a time network on historical results. Learn move preferences and timing from reviewed video sequences. Generate legal CFOP candidates and replay the prediction.
7. Test with known synthetic recordings, invalid labels, chronological training and held-out evaluation. Run a full historical fit and predict a fresh scramble.

## Recording-dependent validation

1. Record 20–30 representative solves across sessions. Include fast turns, regrips, rotations, long pauses and mixed OLL strategies. Check for blur and dropped frames before scaling up.
2. Independently transcribe a subset before viewing proposals. Compare move edit distance, solved replay rate, correction time, stage boundary errors and pause precision/recall. Flag ambiguous footage and keep it out of supervised training.
3. Adjust capture angle, lighting and calibration using the first session. Recheck on a separate session. If tracking fails during rotations, retain corrections and collect additional labeled views for a future tracking model.
4. Retrain after reviewed batches. Reserve later sessions for testing. Compare time MAE against recent pace on identical solves, cross and pair order agreement, last-layer algorithm matches, and move timing errors. Keep predictions hidden until after the actual solve.
5. Continue collecting underrepresented cases. Report sample counts with habits and distinguish inferred gaps from confirmed recognition pauses.
