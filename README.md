# Soccer Tracking & Pitch Registration

[![CI](https://github.com/w4ter-fox/soccer-tracking/actions/workflows/ci.yml/badge.svg)](https://github.com/w4ter-fox/soccer-tracking/actions/workflows/ci.yml)

Player, referee and ball tracking for amateur soccer footage, with automatic pitch registration that maps every player onto a metric 2D pitch — even when the camera pans from the center circle to the goal.

<p align="center">
  <img src="docs/media/demo.gif" alt="Input video (left) and tracking result (right)" width="100%">
</p>

<p align="center">
  <img src="docs/media/demo_2d.gif" alt="Players projected onto a 2D pitch" width="70%">
</p>

<p align="center">
  <img src="docs/media/demo_registration.gif" alt="Pitch lines (magenta) and mowing-stripe boundaries (cyan) projected with the estimated homography" width="70%">
</p>

> 日本語の説明は [README.ja.md](README.ja.md) を参照してください。

## Highlights

- **Tracking that survives occlusion** — YOLO11 + ByteTrack, then offline re-linking of broken tracklets by extrapolating each player's last velocity (Hungarian assignment, team-constrained).
- **Team assignment per track, not per frame** — jersey colors are voted over the whole track (ignoring occluded frames), so a player's color never flickers.
- **Ball tracking as a global path problem** — all candidates (full frame, tiled, and ROI re-detection) are collected, then a dynamic-programming search picks the most plausible trajectory; ballistic (quadratic) fits fill the gaps. Penalty and center spots are rejected in pitch coordinates.
- **Pitch registration without manual clicks** — a 4 M-parameter MobileNetV3 U-Net with Coordinate Attention, trained from scratch on SoccerNet-Calibration, detects 37 pitch landmarks every few frames. Camera motion (ORB) bridges the frames in between, and white lines plus grass mowing stripes refine the homography.

## Pipeline

```mermaid
flowchart LR
    V[Video] --> D[YOLO11 detection]
    D --> T[ByteTrack]
    T --> L[Tracklet re-linking<br/>velocity extrapolation]
    L --> C[Team vote per track]
    D --> B[Ball candidates<br/>full / tiled / ROI]
    B --> P[DP path selection<br/>+ ballistic fit]
    V --> K[Keypoint U-Net<br/>every N frames]
    K --> R[Homography<br/>RANSAC]
    V --> M[Camera motion<br/>ORB]
    R --> G[Registration<br/>lines + stripes refine, smoothing]
    M --> G
    C --> O[Tracking video<br/>+ 2D positions in meters]
    P --> O
    G --> O
```

## Results

| Component | Metric | Value |
|---|---|---|
| Pitch keypoint detector (SoccerNet-Calibration valid, 1,629 images) | PCK@5px (640×352 input) | 0.891 |
| | Images with ≥5 correct keypoints (homography possible) | 95.1% |
| | False detections of off-screen keypoints | 0.3% |
| Registration (synthetic pan from center circle to goal, 300 frames) | Median ground error | 0.17 m |
| Tracklet re-linking (synthetic, 17 breaks of 0.3–2 s) | Correct links / wrong links | 16 / 0 |

The detector is 4.07 M parameters and trains in about one hour on an RTX 3080 (80 epochs).

### Speed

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

## Setup

Tested on Ubuntu (WSL2) with an RTX 3080.
Versions: Ubuntu 26.04, Python 3.12, PyTorch 2.14 (CUDA 13.0).

```bash
sudo apt install -y ffmpeg
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Put videos in `data/` (copy them into the Linux filesystem; reading from `/mnt/c` is slow).

## Usage

Track players and the ball, register the pitch automatically, and export 2D positions:

```bash
uv run soccer-track video3.mov --slowdown 4 --kp-model models/pitch_kp/best.pt
uv run soccer-visualize video3.mov
```

Outputs in `data/`:

| File | Content |
|---|---|
| `<name>_tracking.mp4` | Input video with color-coded boxes (team, referee, goalkeeper) and the ball trail |
| `<name>_positions.csv` | Per-frame positions: image coordinates and pitch coordinates in meters |
| `<name>_tracks.csv` | Per-track team and how it was decided |
| `<name>_homography.npz` | Per-frame image-to-pitch homography |
| `<name>_2d.mp4` | Players on a 2D pitch |

Useful options:

- `--slowdown 4` — the input is slowed down 4× (e.g. iPhone slow motion). Time-based parameters are scaled accordingly.
- `src/soccer_tracking/config.py` — all tunable parameters (`Config`) and the jersey HSV ranges (`DEFAULT_JERSEY_COLORS`).
- `uv run soccer-register video3.mov --kp-model models/pitch_kp/best.pt --debug-video` — writes `<name>_registration.mp4` with the projected pitch lines, to check the registration.
- `uv run soccer-keyframes video3.mov` — click landmarks manually on a few frames if no model is available.

## Training the keypoint detector

```bash
uv run --with SoccerNet python -c "from SoccerNet.Downloader import SoccerNetDownloader as D; D(LocalDirectory='$HOME/data/soccernet').downloadDataTask(task='calibration-2023', split=['train','valid','test'])"
uv run python -m soccer_tracking.kp.convert_soccernet --soccernet ~/data/soccernet/calibration-2023 --out ~/data/sn_keypoints
uv run python -m soccer_tracking.kp.train --data ~/data/sn_keypoints --out models/pitch_kp --workers 4
```

SoccerNet-Calibration annotates line points, not keypoints. `kp/convert_soccernet.py` fits a homography per image from line intersections and line correspondences (normalized DLT), recovers center-circle landmarks geometrically when few intersections are visible, refines against every annotated point, and projects the 37 landmarks. About half of the images (non-main-camera views) are rejected.

To fine-tune on your own footage, `soccer_tracking.kp.annotate` pre-fills landmarks from the registration so you only correct them, and `soccer_tracking.kp.train --extra ... --init ...` mixes them into training.

## Project structure

```
src/soccer_tracking/
├── track.py          pipeline: detection → tracking → re-linking → teams → ball → outputs (CLI: soccer-track)
├── registration.py   per-frame pitch registration (CLI: soccer-register)
├── visualize.py      2D pitch rendering (CLI: soccer-visualize)
├── keyframes.py      manual keyframes, optional (CLI: soccer-keyframes)
├── config.py         all tunable parameters and class IDs
├── ball.py           ball candidates, DP path selection, ballistic fit
├── linking.py        tracklet re-linking by velocity extrapolation
├── teams.py          per-track team decision
├── jersey.py         jersey color classification
├── vision.py         pitch mask, white lines, camera motion, scene cuts
├── video_io.py       frame-accurate reader and H.264 writer
├── pitch.py          pitch model in meters (landmarks and lines)
└── kp/               pitch keypoint detector (convert, model, dataset, train, detect, annotate)
tests/                pytest suite (CPU only; runs in GitHub Actions)
scripts/make_demo.py  builds the GIFs in docs/media
scripts/profile_track.py  per-stage timing of soccer-track
scripts/profile_registration.py  per-stage timing of soccer-register
```

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check src tests scripts
```

The tests use synthetic data (rendered pitch lines, simulated runners and ball trajectories, SoccerNet-style line annotations), so they run without a GPU or video files.

## Limitations

- Not real-time: tracklet re-linking and ball path selection run offline over the whole clip (see [Speed](#speed)).
- The ball is not shown on the 2D pitch: a ground-plane homography cannot place an airborne ball, and frames where the ball is not seen cannot be reconstructed. The ball is shown in the tracking video instead.
- Jersey colors are configured with HSV ranges per match.
- Player identities (names) are not assigned yet; track IDs are anonymous.
- Slow-motion `.mov` files from phones are variable frame rate, so `time_s` in the CSV is approximate.

## Acknowledgements

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [supervision](https://github.com/roboflow/supervision), [trackers](https://github.com/roboflow/trackers), [mplsoccer](https://github.com/andrewRowlinson/mplsoccer), and the [SoccerNet](https://www.soccer-net.org/) Camera Calibration dataset. Model weights trained on SoccerNet are not distributed in this repository; check the SoccerNet terms before sharing them.

This project was developed with assistance from Claude (Anthropic) for code generation, debugging and documentation. Design decisions, experiments on real footage and model training were carried out by the author.