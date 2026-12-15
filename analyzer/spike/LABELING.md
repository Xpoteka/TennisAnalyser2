# Labeling the spike test set

These labels are the ground truth for the spike. Every accuracy number and every confidence
calibration is measured against them, so they must show only what you can actually see. Total
effort is about 2–3 hours, and it can be split over several sessions.

## The clips

The current clips are in Nextcloud, `Dokumente/Tennis/Aufnahmen/Samples/`. `samples.json` there lists,
per clip, the frame range for the ball run and the frames for pose labels. Copy the clips to the
spike's `samples/` folder unchanged so frame numbers stay identical.

## What to label

| Set | Frames | Taken from |
| --- | --- | --- |
| Ball | about 1,500, as **3 runs of about 500 consecutive frames** (about 8 s each at 60 fps) | at least 2 camera heights, both cameras |
| Pose | about 100 frames, **spread out** (for example every 30th frame) | the same clips; both players in each frame |

Pick stretches with real rallies, including serves, net play and moments where the ball is hidden
behind a player.

## Tool: CVAT (already set up)

CVAT runs on the NAS as the TrueNAS app `cvat` (`deploy/cvat-compose.yaml`):
**http://10.10.10.47:30180**, user `tennis`. The password is in `~/.config/cvat/password` on the
dev VM. Ask Claude for it, and change it under the user menu if you like.

The project **Tennis spike labels** is ready, with the labels `ball` (points) and `player` (skeleton,
17 COCO keypoints; "left" is the player's own left). It has one task per clip and kind:

| Task | Frames shown | Job |
| --- | --- | --- |
| `<clip> ball` | the 500 frames of the clip's ball range, in a row | label every frame |
| `<clip> pose` | every 60th frame only (17–37 frames) | label both players on each frame |

There are four ball tasks; `2026-10-04_s02_B_0082_t46 ball` is the optional fourth run. CVAT counts
frames from 0 inside each task. The export converts them back to the video's frame numbers, so
ignore the frame number CVAT shows.

The tasks show the full 3840×2160 frames (JPEG quality 95). Frames load a moment after you
press F; wait until the picture has changed before you click.

Workflow per task: open the job, label, **Save** (Ctrl+S) often. When the task is done, set the job
state to **completed** (Menu → Change job state). Only completed tasks are exported.

Handy keys: F / D for next/previous frame, N to start a new shape (pick `ball` and the Points shape,
or `player` and Skeleton), Ctrl+Z to undo. Zoom with the mouse wheel to place the ball exactly.

## Ball rules

- One point per frame at the **centre of the ball**. For a motion-blurred streak, the centre of the streak.
- Ball not visible (hidden, out of frame, can't tell it apart) → **no point on that frame**. Never
  place it where you think it should be.
- Use **shape** mode (a point on each frame), not track mode. Track mode fills the frames between
  your clicks with interpolated positions, which are guesses.
- More than one ball in view (a spare ball on the court) → label only the ball in play.

## Pose rules

- One skeleton per player on court. Ignore people off court, ball kids and spectators.
- Each keypoint gets one state:
  - **visible**: you can see it, so place it exactly.
  - **occluded**: hidden (behind the body or the racket), but its position is obvious from the
    body. Place it and set CVAT's *occluded* flag.
  - **outside**: you can't tell where it is. Mark it as *outside*/not labeled. Never guess.
- Wrists and elbows matter most for shot detection later, so be most careful with those.

## Export and hand-off

No manual export: say "labels done", and Claude runs

    python cvat_labels.py export --out-dir /mnt/HDDs/tennis/labels

It writes `<clip>.ball.json` and `<clip>.pose.json` with video frame numbers (format in the
docstring of `cvat_labels.py`). `<clip>` is the video's file name without its extension.

Don't pre-label with any of the models being tested (YOLO11-Pose, RTMPose, TrackNet, WASB).
Correcting a model's output biases the labels towards that model's mistakes.

## How the 2026-10-04 labels were made

Exported on 2026-12-15 to `/mnt/HDDs/tennis/labels/` (8 files).

| Set | Count | Made by |
| --- | --- | --- |
| Ball | A 491, B 384, C 493, D 215 points (frames with a visible ball in each 500-frame run) | clicked by hand in CVAT; checked for points that leave the ball's path or stay put while it moves, fixed by hand |
| Pose | 190 skeletons on 95 frames, both players | A frames 0–3 and the far player on A frame 30 by hand; all others pre-labelled with ViTPose+ large (`usyd-community/vitpose-plus-large`, person boxes from RT-DETR `PekingU/rtdetr_r50vd_coco_o365`), then reviewed and corrected by hand. In B and D no point was moved. |

ViTPose is not one of the models under test, so the pre-labels do not favour YOLO11-Pose or RTMPose,
but pose accuracy is measured against labels that lean towards ViTPose where the reviewer accepted
its output. On the 8 hand-made skeletons ViTPose was 2–8 px (1–2 % of body height) off for most
keypoints, with single misses up to 260 px (a wrist). No keypoint is flagged *occluded*, so only
"labelled vs. not labelled" is usable, not visible vs. occluded.

The first labelling round used CVAT's 960×540 video preview, in which the ball could freeze for a few
frames; those points were found and corrected on the full-resolution frames.
