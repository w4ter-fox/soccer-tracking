# Performance

[Back to README](../README.md)

Measured on an RTX 3080 (Ubuntu 26.04 on WSL2, Python 3.12, PyTorch 2.14 with CUDA 13.0) with the default, accuracy-first settings: YOLO11x at 1280 px input, plus a 2×2 tiled ball pass on every frame. The pipeline is built for post-match analysis, not live use.

| Run (630 frames, 9.4 s of real time; before the optimizations below) | Time | Throughput |
|---|---|---|
| Registration + tracking (`--re-register`) | ~190 s | 3.3 fps |
| Tracking only (registration cached) | ~100 s | 6.2 fps |

Where the time goes (before the optimizations below; registration + tracking, measured per stage with `scripts/profile_track.py`):

| Stage | Time | Share |
|---|---|---|
| Pitch registration, excluding YOLO (keypoints every 5 frames, camera motion, line and stripe refinement) | 74.6 s | 39% |
| YOLO: ball pass on 2×2 tiles | 68.5 s | 36% |
| YOLO: main player and ball detection | 20.4 s | 11% |
| YOLO: calls inside registration | 15.4 s | 8% |
| YOLO: ball re-detection around the predicted position (168 frames) | 3.3 s | 2% |
| Video decoding and H.264 encoding | 3.9 s | 2% |
| Everything else (tracking, re-linking, team vote, ball DP and fit, drawing) | 3.5 s | 2% |

- YOLO11x inference takes about 57% of the time. The tiled ball pass alone costs more than three times the main detection.
- The offline steps (tracklet re-linking, ball path DP, ballistic fit) take under 0.1 s in total. What prevents live use is that they need future frames, not their cost.

Inside pitch registration (before the optimizations below: 89.4 s, measured per step with `scripts/profile_registration.py`):

| Step | Time | Share | Per call |
|---|---|---|---|
| Least-squares fit of projected lines and stripes (631 fits: keyframes and every 2nd frame) | 28.6 s | 32% | 28–57 ms |
| Camera motion (ORB) | 22.4 s | 25% | 36 ms |
| YOLO11s person boxes (to mask players out of line and feature detection) | 14.7 s | 16% | 23 ms |
| Stripe period and phase search (one brute-force search over all edge points) | 8.5 s | 10% | — |
| Stripe edge extraction and distance transforms | 9.2 s | 10% | — |
| Keypoint U-Net forward pass (every 5th frame, 126 calls) | 1.5 s | 2% | 11.7 ms |
| Keypoint pre/post-processing and RANSAC homography | 0.8 s | 1% | 6.1 ms |
| Everything else | 3.6 s | 4% | — |

- The learned keypoint detector is not the bottleneck. One forward pass takes 11.7 ms (batch 1), about half of the YOLO11s pass that only masks players. Running it on every frame would cost about 11 s in total, less than the 22 s of ORB camera motion.
- About three quarters of the registration time is CPU work: the least-squares refinement (numerical Jacobian, 16 residual evaluations per Jacobian), ORB, and the stripe search and extraction.
- Possible speed-ups (not tried yet): an analytic Jacobian for the refinement, one shared person-detection pass for registration and tracking, the tiled ball pass only when the ball is lost, and FP16 or TensorRT for YOLO.

Optimizations so far (measured the same way; output compared with the previous version over all 630 frames):

| Change | Step before → after | Registration total | Output |
|---|---|---|---|
| Stripe search: weight 0.01 m histogram bins instead of looping over every edge point | 8.50 s → 0.10 s | 89.4 s → 82.3 s | Identical (same stripe period and phase, 0.000 m homography difference) |
