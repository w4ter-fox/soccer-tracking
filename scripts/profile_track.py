"""soccer-track の段階ごとの処理時間を計測する（track.py は変更しない）

使い方（リポジトリの直下で実行）:
  uv run python scripts/profile_track.py video3.mov --slowdown 4 \
      --kp-model models/pitch_kp/best.pt --re-register
"""

import sys
import time
from collections import defaultdict
from functools import wraps

import supervision as sv
import torch
import trackers
import ultralytics

from soccer_tracking import registration, track, video_io
from soccer_tracking.config import Config

CUDA = torch.cuda.is_available()


class Profiler:
    """入れ子の計測。子の時間を引いた「その段階だけの時間」も集計する"""

    def __init__(self):
        self.incl = defaultdict(float)
        self.excl = defaultdict(float)
        self.calls = defaultdict(int)
        self.stack = []  # [名前, 開始時刻, 子の時間]

    def enter(self, name):
        self.stack.append([name, time.perf_counter(), 0.0])

    def exit(self):
        if CUDA:
            torch.cuda.synchronize()  # GPU の処理が終わるまで待ってから測る
        name, t0, child = self.stack.pop()
        dt = time.perf_counter() - t0
        self.incl[name] += dt
        self.excl[name] += dt - child
        self.calls[name] += 1
        if self.stack:
            self.stack[-1][2] += dt


P = Profiler()


def timed(name, fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        P.enter(name)
        try:
            return fn(*args, **kwargs)
        finally:
            P.exit()

    return wrapper


def timed_gen(name, gen_fn):
    """フレームを1枚取り出すたびの時間だけを測る"""

    @wraps(gen_fn)
    def wrapper(*args, **kwargs):
        it = iter(gen_fn(*args, **kwargs))
        while True:
            P.enter(name)
            try:
                item = next(it)
            except StopIteration:
                P.exit()
                return
            P.exit()
            yield item

    return wrapper


class TimedModel:
    """YOLO の推論を、どの段階から呼ばれたか別に測る"""

    def __init__(self, model):
        self._model = model

    def __call__(self, *args, **kwargs):
        where = P.stack[-1][0] if P.stack else "選手とボールの検出（メイン）"
        P.enter(f"YOLO 推論：{where}")
        try:
            return self._model(*args, **kwargs)
        finally:
            P.exit()

    def __getattr__(self, name):
        return getattr(self._model, name)


_YOLO = ultralytics.YOLO


def make_yolo(*args, **kwargs):
    P.enter("YOLO の読み込み")
    try:
        return TimedModel(_YOLO(*args, **kwargs))
    finally:
        P.exit()


def install():
    ultralytics.YOLO = make_yolo
    sv.get_video_frames_generator = timed_gen("動画の読み込み（デコード）", sv.get_video_frames_generator)
    sv.Detections.from_ultralytics = staticmethod(timed("検出結果の変換", sv.Detections.from_ultralytics))
    trackers.ByteTrackTracker.update = timed("ByteTrack", trackers.ByteTrackTracker.update)
    sv.BoxAnnotator.annotate = timed("描画：箱とラベル", sv.BoxAnnotator.annotate)
    sv.LabelAnnotator.annotate = timed("描画：箱とラベル", sv.LabelAnnotator.annotate)
    video_io.FFmpegWriter.write_frame = timed("H.264 書き出し", video_io.FFmpegWriter.write_frame)
    video_io.FFmpegWriter.__exit__ = timed("H.264 書き出し（終了処理）", video_io.FFmpegWriter.__exit__)
    registration.run = timed("位置合わせ（registration 全体）", registration.run)
    for name, label in [
        ("get_pitch_mask", "ピッチの領域（マスク）"),
        ("classify_by_jersey_color", "ユニフォームの色判定"),
        ("occlusion_flags", "重なりの判定"),
        ("detect_ball_tiled", "ボール：タイル分割の推論"),
        ("search_ball_roi", "ボール：予測位置の再検出"),
        ("merge_candidates", "ボール：候補の統合"),
        ("filter_ball_candidates", "ボール：候補の絞り込み"),
        ("link_tracklets", "トラックのつなぎ直し"),
        ("resolve_teams", "チームの決定"),
        ("select_ball_path", "ボール：経路選択（DP）"),
        ("fit_ball_trajectory", "ボール：弾道フィット"),
        ("frame_records", "2D座標の記録"),
        ("draw_ball", "描画：ボール"),
        ("write_outputs", "CSV などの書き出し"),
    ]:
        setattr(track, name, timed(label, getattr(track, name)))


def report(total):
    cfg = Config()
    print("\n==== 段階ごとの処理時間 ====")
    print(
        f"モデル: {cfg.model} / imgsz: {cfg.imgsz} / ball_tiles: {cfg.ball_tiles} / GPU: "
        + (torch.cuda.get_device_name(0) if CUDA else "なし")
    )
    print(f"{'段階':<36}{'回数':>7}{'時間[s]':>10}{'割合':>8}")
    rows = sorted(P.excl.items(), key=lambda kv: -kv[1])
    for name, t in rows:
        print(f"{name:<36}{P.calls[name]:>7}{t:>10.2f}{100 * t / total:>7.1f}%")
    other = total - sum(P.excl.values())
    print(f"{'その他（ループ内の Python 処理など）':<36}{'':>7}{other:>10.2f}{100 * other / total:>7.1f}%")
    print(f"{'合計':<36}{'':>7}{total:>10.2f}")


if __name__ == "__main__":
    install()
    sys.argv = ["soccer-track"] + sys.argv[1:]
    t0 = time.perf_counter()
    track.main()
    report(time.perf_counter() - t0)
