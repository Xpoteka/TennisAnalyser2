# Step 5 results – Arc Pro B70 on TrueNAS, 2026-12-15

Third sweep (`sweep.py` + `parity.py`, image from main after #11): **64/64 runs completed.**
Raw data: `sweep.json` (FPS per run), `parity.json` (runtime comparisons). Clips: the four
2026-10-04 samples (4K59.94 HEVC, see `samples.json` in the samples folder).

## Throughput (end-to-end FPS incl. 4K HEVC decode; pose: 600 frames, ball: 3 × 500 frames, median)

| Model | XPU | OpenVINO GPU | CPU (OpenVINO) |
| --- | ---: | ---: | ---: |
| YOLO11-pose m (1280) | 60.9 | 48.4 | 1.7 |
| YOLO11-pose x (1280) | 34.8 | 35.5 | – |
| RTMPose m / x (YOLO11x detector, 1280) | – | 29.9 / 26.4 | 0.7 (m) |
| WASB 512 fp32 | 82.2 | 72.2 | 20.8 |
| WASB 512 fp16 | – | 45.7 | – |
| WASB 1024 fp32 | – | 36.6 | – |
| TrackNetV2 512 fp32 | 58.9 | 48.6 | – |
| YOLO11x "sports ball" (1280) | – | 34.8 | – |

End-to-end FPS varies by up to ±30 % between clips for the same model (decode and host load on the
NAS); `infer_ms` in `sweep.json` is steadier. Every pose and ball candidate runs at or above real
time-ish batch speed on the B70; on the CPU pose is 35–40× slower – the GPU is required.

## Parity (same model, different runtime, frame by frame)

- **Ball: identical.** WASB and TrackNetV2 on XPU, OpenVINO-GPU and CPU: 100 % ball/no-ball
  agreement, position differences ≤ 0.1 px. Runtime can be chosen on speed alone.
- **RTMPose CPU vs OpenVINO-GPU:** median 0.4 px, p95 1.5–2.2 px; 99–100 % of players matched
  (rare outliers up to 97 px come from the person detector picking a slightly different box).
- **YOLO11-pose vs XPU:** median 0.5–0.9 px. p95 is 1.5–3.1 px for size x, but 2.0–4.4 px for
  size m, so 4 of 16 m-pairs exceed the proposed 4 px gate. The typical outlier is exactly
  √18 = 4.24 px: the model runs at 1280 px, so one model pixel is 3 px at 4K and the runtimes
  differ by one model pixel in x and y. OpenVINO-GPU also computes in FP16 by default regardless
  of the FP32 export (identical results before and after #11); the true CPU (FP32) shows the same
  spread, so this is quantisation at model resolution, not a runtime defect.

**Proposal for the decision (step 7):** state the parity gate in model-input pixels – p95 ≤ 1.5
model px (4.5 px at 4K for a 1280 input). Under that gate all pairs pass. Not applied here; the
numbers above are as measured against the original 4 px gate.

## Notes
- WASB 1024 on OpenVINO-GPU failed in the second sweep on all three clips (`USM … error -5`,
  38 MB allocation) and ran cleanly in the third. Intermittent; watch for it.
- The first two sweeps found and fixed four bugs (#10, #11), including a "CPU" baseline that
  actually ran on the GPU via OpenVINO `AUTO`.
