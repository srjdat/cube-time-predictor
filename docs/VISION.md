# Camera setup and review

Use a fixed, unmirrored camera above the cube and slightly to one side. Arrange the shot so three faces are visible, with one on top and a vertical seam between the other two. Treat the lower left face as the front, the lower right as the right. These names describe the image. You can hold white on the bottom while solving.

Keep the cube large in the frame. Use diffuse light, short exposure and a high capture rate if available. Pick a comfortable location for your hands and mark it on the mat. The decoder samples **fixed image coordinates**. Moving the cube more than about half a sticker can put samples on a different sticker. Whole-cube rotations work best when the cube returns to the same position and angle. Use one constant-frame-rate clip per solve and include the scrambled state before turning and the solved state at the end.

## Calibrate

1. Choose a clip with a clear scrambled frame showing all six colors. Press **n** to advance about 0.1 seconds at a time before clicking any points. Press **u** to undo a click or **q** to cancel.
2. Click the middle of a visible sticker for each requested color. The standard color scheme uses white U, red R, green F, yellow D, orange L and blue B. For a different color scheme, follow the face letters relative to the original scrambling orientation.
3. Click the four **outer corners** of each face in order, starting on the top face, then front, then right. For the top face, start at the back left, then back right, near right (the three-face junction), near left. For the front, start at its upper left, then the junction, lower right, lower left. For the right, start at the junction, then upper right, lower right, lower left.
4. Check that each black dot falls inside its sticker. Press **Enter** to save. Recalibrate after changing camera position, lighting, resolution, or cube.

## Optional translation tracking

For mild hand drift, set `"track": true` in the saved calibration JSON. Start each clip with the cube aligned to the calibration grid. Tracking starts from frame zero, even if you advanced to a later frame during calibration. The default is a fixed grid.

The tracker estimates the common shift of the sticker borders with forward and backward optical flow. It requires at least six consistent patches across the visible faces. It freezes the last accepted offset when the shift is unreliable, exceeds three sticker widths from the initial position, or moves the sampling points outside the frame. The diagnostics count these rejected updates in `rejected_tracks`. Check for drift during review. Tilting, moving toward the lens, or hiding the cube may require manual annotation. The tracker only compensates for translation.

## Interpret a draft

The palette classifies small sampled patches in Lab color space. Center colors identify one of 24 cube orientations. Frames with implausible centers or too few confident colors are skipped. The decoder keeps up to 32 candidate cube states per aligned frame, extending each by zero or one outer turn. It favors agreement with visible stickers and charges a small cost for each turn. A half turn can appear as two quarter turns. Slice and wide moves may require manual conversion to equivalent outer turns and a grip change.

The video diagnostics show aligned frame count, changes in visible center colors and whether replay solves the scramble. A solved replay can still contain extra or incorrect turns. Review the sequence and timestamps against the clip, especially during fast finger tricks, occlusions and rotations. The estimated end of a turn is the end of its first decoded frame. Its onset uses preceding motion up to roughly 0.14 seconds. Timing uses decoded frame number divided by the nominal capture rate.

Motion pauses are internal intervals of at least 0.30 seconds with little frame change in the cube region, or the full frame when calibration is omitted. Hand movements and camera motion can hide a pause. Duplicate frames can create one. The reviewed CFOP report measures gaps between timed turns independently. Neither signal identifies the reason for a pause.
