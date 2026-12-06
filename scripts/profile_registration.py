"""soccer-register（位置合わせ）の段階ごとの処理時間を計測する（registration.py は変更しない）

使い方（リポジトリの直下で実行）:
  uv run python scripts/profile_registration.py video3.mov --kp-model models/pitch_kp/best.pt
"""

import sys
import time
from collections import defaultdict
from functools import wraps

import supervision as sv
import torch
import ultralytics

from soccer_tracking import registration, vision
from soccer_tracking.kp import detect as kpdet

CUDA = torch.cuda.is_available()
PHASE = {"name": "0 準備（モデルの読み込みなど）", "t": None}
PHASE_TIME = defaultdict(float)
HOOKED = []


def sync():
    if CUDA:
        torch.cuda.synchronize()


class Profiler:
    """入れ子の計測。子の時間を引いた「その項目だけの時間」を段階ごとに集計する"""

    def __init__(self):
        self.excl = defaultdict(float)
        self.calls = defaultdict(int)
        self.stack = []  # [キー, 開始時刻, 子の時間, GPU を待つか]

    def enter(self, key, gpu=False):
        if gpu:
            sync()
        self.stack.append([key, time.perf_counter(), 0.0, gpu])

    def exit(self):
        if self.stack[-1][3]:
            sync()
        key, t0, child, _ = self.stack.pop()
        dt = time.perf_counter() - t0
        self.excl[key] += dt - child
        self.calls[key] += 1
        if self.stack:
            self.stack[-1][2] += dt


P = Profiler()


def key(label):
    return (PHASE["name"], label)


def timed(label, fn, gpu=False):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        P.enter(key(label), gpu)
        try:
            return fn(*args, **kwargs)
        finally:
            P.exit()

    return wrapper


def timed_gen(label, gen_fn):
    """フレームを1枚取り出すたびの時間だけを測る"""

    @wraps(gen_fn)
    def wrapper(*args, **kwargs):
        it = iter(gen_fn(*args, **kwargs))
        while True:
            P.enter(key(label))
            try:
                item = next(it)
            except StopIteration:
                return
            finally:
                P.exit()
            yield item

    return wrapper


def set_phase(name):
    now = time.perf_counter()
    PHASE_TIME[PHASE["name"]] += now - PHASE["t"]
    PHASE["name"], PHASE["t"] = name, now


_print = print


def phase_print(*args, **kwargs):
    """registration.py のログの表示で、いまどの段階かを切り替える"""
    msg = " ".join(str(a) for a in args)
    if msg.startswith("1/3"):
        set_phase("1 動きとキーフレーム（全フレーム）")
    elif "フレーム / カット" in msg:
        set_phase("2 縞の推定と前後のつなぎ")
    elif msg.startswith("2/3"):
        set_phase("3 白線と縞の補正")
    elif msg.startswith("  補正を採用"):
        set_phase("4 補間・平滑化・保存")
    _print(*args, **kwargs)


class TimedModel:
    def __init__(self, model):
        self._model = model

    def __call__(self, *args, **kwargs):
        P.enter(key("YOLO11s：選手の位置"), gpu=True)
        try:
            return self._model(*args, **kwargs)
        finally:
            P.exit()

    def __getattr__(self, name):
        return getattr(self._model, name)


_YOLO = ultralytics.YOLO


def make_yolo(*args, **kwargs):
    P.enter(key("YOLO の読み込み"), gpu=True)
    try:
        return TimedModel(_YOLO(*args, **kwargs))
    finally:
        P.exit()


_kd_init = kpdet.KeypointDetector.__init__


def kd_init(self, *args, **kwargs):
    P.enter(key("キーポイント：モデルの読み込み"), gpu=True)
    try:
        _kd_init(self, *args, **kwargs)
    finally:
        P.exit()
    # 検出器が持っている nn.Module の順伝播だけを別に測る
    for attr, val in vars(self).items():
        if isinstance(val, torch.nn.Module):
            val.register_forward_pre_hook(lambda m, i: P.enter(key("キーポイント：U-Net の順伝播"), gpu=True))
            val.register_forward_hook(lambda m, i, o: P.exit())
            HOOKED.append(attr)


def install():
    ultralytics.YOLO = make_yolo
    sv.get_video_frames_generator = timed_gen("動画の読み込み（デコード）", sv.get_video_frames_generator)
    vision.CameraMotionEstimator.update = timed("カメラの動き（ORB）", vision.CameraMotionEstimator.update)
    kpdet.KeypointDetector.__init__ = kd_init
    kpdet.KeypointDetector.__call__ = timed(
        "キーポイント：前処理と後処理", kpdet.KeypointDetector.__call__, gpu=True
    )
    kpdet.homography_from_detections = timed(
        "キーポイント：ホモグラフィ（RANSAC）", kpdet.homography_from_detections
    )
    registration.Refiner.scores = timed("補正前後のスコア", registration.Refiner.scores)
    for name, label in [
        ("get_pitch_mask", "ピッチの領域（マスク）"),
        ("white_line_mask", "白線の抽出"),
        ("is_scene_cut", "カットの判定"),
        ("distance_map", "距離変換"),
        ("stripe_edge_mask", "芝の縞の抽出"),
        ("estimate_stripes", "縞の幅と位置の推定"),
        ("least_squares", "最小二乗（白線・縞への合わせ込み）"),
        ("savgol_filter", "平滑化"),
    ]:
        setattr(registration, name, timed(label, getattr(registration, name)))
    registration.print = phase_print


def report(total):
    print("\n==== 位置合わせの段階ごとの処理時間 ====")
    if CUDA:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    if HOOKED:
        print(f"U-Net の順伝播は KeypointDetector.{', '.join(HOOKED)} で計測")
    else:
        print("U-Net の順伝播は個別に測れませんでした（「前処理と後処理」に含まれます）")
    print(f"{'項目':<38}{'回数':>7}{'時間[s]':>10}{'ms/回':>9}{'割合':>8}")
    for phase in sorted(PHASE_TIME):
        pt = PHASE_TIME[phase]
        print(f"\n[{phase}] {pt:.2f} 秒（{100 * pt / total:.1f}%）")
        items = sorted(((lab, t) for (ph, lab), t in P.excl.items() if ph == phase), key=lambda x: -x[1])
        for lab, t in items:
            n = P.calls[(phase, lab)]
            print(f"  {lab:<36}{n:>7}{t:>10.2f}{1000 * t / n:>9.1f}{100 * t / total:>7.1f}%")
        other = pt - sum(t for _, t in items)
        print(f"  {'その他（上に含まれない処理）':<36}{'':>7}{other:>10.2f}{'':>9}{100 * other / total:>7.1f}%")
    print(f"\n合計 {total:.2f} 秒")


if __name__ == "__main__":
    install()
    sys.argv = ["soccer-register"] + sys.argv[1:]
    t0 = time.perf_counter()
    PHASE["t"] = t0
    registration.main()
    set_phase("終了")
    report(time.perf_counter() - t0)
