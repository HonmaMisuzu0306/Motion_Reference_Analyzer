"""用缓存的 DINOv2 特征比较快切和短闪识别规则。"""

import argparse
import json
import subprocess
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F


WORKTREES = Path("C:/Users/12723/.codex/worktrees")
ROOT = WORKTREES / "mra-v19-temporal/Motion_Reference_Analyzer"
V20 = WORKTREES / "mra-v20-contour-reveal/Motion_Reference_Analyzer"
V21 = WORKTREES / "mra-v21-recurrence/Motion_Reference_Analyzer"
MODEL_DIR = Path("C:/Users/12723/.cache/mra-v21-dino/model")
CORE_PYTHON = Path("C:/Motion_Reference_Analyzer/core/.venv/Scripts/python.exe")
FILMS = ("summer", "gravity", "layers", "rail", "bird")
P3 = ("airbreak", "spring", "moon", "aqua", "slice", "airwait")
BLIND = ("donut", "youth")
HISTORICAL_HOLDOUT = ("moon", "aqua", *BLIND)
METHODS = ("v18", "A0 · 旧纯DINOv2", "A1 · 新纯DINOv2", "B1 · v18 + 新DINOv2")
INSERTS = (("gravity", 2334, 2335), ("gravity", 3810, 3811),
           ("gravity", 3828, 3829), ("rail", 983, 985))
BATCH = 64
MIN_JUMP = 0.14  # Cosine distance on the combined image features.
PEAK_RATIO = 1.4  # A cut should stand above the motion around it.
FULL_FRAME_JUMP = 0.46
RETURN_SIMILARITY = 0.84
STRUCTURE_SIMILARITY = 0.62
RETAINED_REGIONS = 3  # One third of the 3x3 grid still shows the same picture.


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=1)
def load_model(device):
    from transformers import Dinov2Model

    dtype = torch.float16 if device == "cuda" else torch.float32
    return Dinov2Model.from_pretrained(MODEL_DIR, local_files_only=True).to(device, dtype).eval()


def extract(path, device):
    frames = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 128, 128, 3)
    print(f"{path.parent.name}: extracting {len(frames)} frames", flush=True)
    return extract_batches((frames[i:i + BATCH].copy() for i in range(0, len(frames), BATCH)), device)


@torch.inference_mode()
def extract_batches(frame_batches, device):
    model = load_model(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    batches = []
    for frames in frame_batches:
        bgr = torch.from_numpy(frames).to(device)
        black = (bgr.amax(dim=-1) <= 8).float().mean(dim=(1, 2))
        white = (bgr.amin(dim=-1) >= 247).float().mean(dim=(1, 2))
        flat = torch.maximum(black, white) >= 0.98
        rgb = bgr.flip(-1).permute(0, 3, 1, 2).float().div_(255)
        rgb = F.interpolate(rgb, size=(126, 126), mode="bilinear", align_corners=False, antialias=True)
        tokens = model(((rgb - mean) / std).to(model.dtype)).last_hidden_state.float()
        cls, patches = tokens[:, 0], tokens[:, 1:]
        patch_mean = patches.mean(dim=1)
        # Keep nine coarse regions of the 9x9 patch grid as well as its global mean.
        grid = patches.transpose(1, 2).reshape(len(tokens), -1, 9, 9)
        spatial = F.avg_pool2d(grid, 3).flatten(2).transpose(1, 2)
        features = torch.cat((cls[:, None], patch_mean[:, None], spatial), dim=1)
        features = F.normalize(features, dim=-1).flatten(1)
        batches.append(torch.cat((features, flat[:, None]), dim=1).cpu().numpy())

    return np.concatenate(batches)


def feature_data(path):
    media = path.stat()
    model_time = (MODEL_DIR / "model.safetensors").stat().st_mtime_ns
    cache = Path(gettempdir()) / "mra-quick-dino"
    for device in ("cuda", "cpu"):
        key = f"v1-{path.parent.name}-{device}-{media.st_size}-{media.st_mtime_ns}-{model_time}.npy"
        cached = cache / key
        if cached.is_file():
            return np.load(cached, mmap_mode="r", allow_pickle=False)
    return extract(path, "cuda" if torch.cuda.is_available() else "cpu")


def image_similarity(cosine):
    # Give CLS, global patch mean, and the spatial grid equal weight.
    return (cosine[:, 0] + cosine[:, 1] + cosine[:, 2:].mean(axis=1)) / 3


def dino_cuts(data):
    flat = data[:, -1].astype(bool)
    features = data[:, :-1].reshape(len(data), 11, -1)
    cosine = {lag: np.einsum("nrd,nrd->nr", features[:-lag], features[lag:])
              for lag in range(1, 5)}
    similarity = image_similarity(cosine[1])
    jump = np.r_[0, np.clip(1 - similarity, 0, 2), 0]
    before, edge, after = jump[:-2], jump[1:-1], jump[2:]
    strong = (edge >= MIN_JUMP) & (edge >= PEAK_RATIO * (before + after) / 2)
    peaks = (edge > before) & (edge >= after)
    flashes = np.zeros(len(data), dtype=bool)
    inserts = np.zeros_like(flashes)
    for length in (1, 2):
        first = np.arange(1, len(data) - length)
        last = first + length
        middle = flat[first] if length == 1 else flat[first] & flat[first + 1]
        flash = middle & ~flat[first - 1] & ~flat[last]
        flashes[first[flash]] = flashes[last[flash]] = True

        weakest_edge = np.minimum(jump[first], jump[last])
        # Use both sides as context even if a neighboring blank creates a large jump on one side.
        nearby = (jump[first - 1] + jump[last + 1]) / 2
        if length == 2:
            nearby = np.maximum(nearby, jump[first + 1])
        textured = ~flat[first] & ~flat[last - 1]
        short = textured & (weakest_edge >= np.maximum(MIN_JUMP, PEAK_RATIO * nearby))
        inserts[first[short]] = inserts[last[short]] = True

    a0 = (np.r_[False, strong & peaks] & ~flashes) | inserts
    keep = (np.r_[False, strong] & ~flashes) | inserts
    # Large jumps between textured frames can cut anywhere in a run of rapid cuts.
    direct = np.r_[False, (edge >= FULL_FRAME_JUMP) & ~flat[:-1] & ~flat[1:]]
    suppress = np.zeros_like(flashes)
    for length in (1, 2, 3):
        first = np.arange(1, len(data) - length)
        last = first + length
        returned = image_similarity(cosine[length + 1])
        disturbance = (returned >= RETURN_SIMILARITY) & ~flat[first - 1] & ~flat[last]
        for offset in range(length):
            left = cosine[offset + 1][first - 1]
            right = cosine[length - offset][first + offset]
            close = np.maximum(left, right)
            retained = (close[:, 2:] >= RETURN_SIMILARITY).sum(axis=1)
            related = (image_similarity(close) >= STRUCTURE_SIMILARITY) | (retained >= RETAINED_REGIONS)
            disturbance &= related | flat[first + offset]
        # Only suppress jumps larger than the change between the two returning frames.
        for offset in range(length + 1):
            edge_frame = first + offset
            suppress[edge_frame[disturbance & (jump[edge_frame] > 1 - returned)]] = True

    a1 = (a0 | direct) & ~suppress
    return np.flatnonzero(a0).tolist(), np.flatnonzero(a1).tolist(), (keep | direct) & ~suppress


class Score(NamedTuple):
    counts: tuple[int, int, int]
    pairs: dict[int, int]
    found: list[int]


def score(window, cuts):
    truth = window["cuts"]
    found = [p for p in cuts if window["start"] <= p < window["stop"]
             and not any(a <= p < b for a, b in window["exclude"])]

    # Same ±1 frame matching as run_baseline.py: most pairs, then least error, then later cuts.
    @lru_cache(maxsize=None)
    def match(i, j):
        if i == len(truth) or j == len(found):
            return (0, 0, 0), ()
        choices = [match(i + 1, j), match(i, j + 1)]
        offset = found[j] - truth[i]
        if abs(offset) <= 1:
            (count, distance, early), pairs = match(i + 1, j + 1)
            quality = (count + 1, distance - abs(offset), early - int(offset < 0))
            choices.append((quality, ((truth[i], found[j]),) + pairs))
        return max(choices, key=lambda choice: choice[0])

    pairs = dict(match(0, 0)[1])
    tp = len(pairs)
    return Score((tp, len(found) - tp, len(truth) - tp), pairs, found)


def metrics(counts):
    tp, fp, fn = counts
    fractions = ((tp, tp + fp), (tp, tp + fn), (2 * tp, 2 * tp + fp + fn))
    rates = "/".join(f"{num / den:.1%}" if den else "-" for num, den in fractions)
    return f"{tp}/{fp}/{fn} · {rates}"


def print_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def video_batches(cv2, path, timestamps):
    capture = cv2.VideoCapture(str(path))
    batch = []
    try:
        while (result := capture.read())[0]:
            timestamps.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            batch.append(cv2.resize(result[1], (128, 128), interpolation=cv2.INTER_AREA))
            if len(batch) == BATCH:
                yield np.stack(batch)
                batch.clear()
        if batch:
            yield np.stack(batch)
        if not timestamps:
            raise ValueError(f"无法解码视频：{path}")
    finally:
        capture.release()


def product_cuts(path, timestamps):
    code = """import json, sys
from time import perf_counter
from video.scene_detect import detect_scene_index

started = perf_counter()
shots = detect_scene_index(sys.argv[1])
print(json.dumps(([shot['start'] for shot in shots[1:]], shots[-1]['end'], perf_counter() - started)))
"""
    core = Path(__file__).resolve().parents[1] / "core"
    result = subprocess.run([str(CORE_PYTHON), "-B", "-c", code, str(path)], cwd=core,
                            check=True, stdout=subprocess.PIPE, text=True)
    times, duration, elapsed = json.loads(result.stdout)
    following = np.searchsorted(timestamps, times).clip(0, len(timestamps) - 1)
    previous = (following - 1).clip(0)
    nearest = np.where(np.abs(timestamps[previous] - times) < np.abs(timestamps[following] - times),
                       previous, following)
    return sorted(set(nearest.tolist()) - {0}), duration, elapsed


def unique_cuts(v18, a1):
    v18_only, a1_only = set(v18), set(a1)
    cuts = sorted(v18_only | a1_only)
    # A gap of two frames separates independent ±1 matching decisions.
    for _, run in groupby(enumerate(cuts), key=lambda item: item[1] - item[0]):
        frames = {frame for _, frame in run}
        truth, found = sorted(frames & v18_only), sorted(frames & a1_only)
        if truth and found:
            window = dict(cuts=truth, start=found[0], stop=found[-1] + 1, exclude=())
            pairs = score(window, found).pairs
            v18_only.difference_update(pairs)
            a1_only.difference_update(pairs.values())
    return sorted(v18_only), sorted(a1_only)


def write_sheet(cv2, path, output, timestamps, differences):
    rows = [(label, cuts[i]) for label, cuts in zip(("v18 only", "A1 only"), differences)
            for i in np.linspace(0, len(cuts) - 1, min(4, len(cuts)), dtype=int)]
    wanted = {n for _, cut in rows for n in range(max(0, cut - 2), min(len(timestamps), cut + 3))}
    frames = {}
    if wanted:
        capture = cv2.VideoCapture(str(path))
        try:
            for n in range(max(wanted) + 1):
                if not capture.grab():
                    raise OSError(f"拼图解码在第 {n} 帧中断：{path}")
                if n in wanted:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise OSError(f"无法读取第 {n} 帧：{path}")
                    frames[n] = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        finally:
            capture.release()

    sheet = np.full((48 + 220 * max(1, len(rows)), 1744, 3), 25, dtype=np.uint8)

    def label(value, x, y, color=(232, 232, 232), size=0.62):
        cv2.putText(sheet, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    label("Scene cuts  |  0-based frames  |  t = first frame after the cut", 12, 31, size=0.8)
    if not rows:
        label("No differences within +/-1 frame", 12, 90)
    for row, (method, cut) in enumerate(rows):
        y = 48 + row * 220
        accent = (110, 190, 255) if method == "v18 only" else (240, 218, 93)
        label(method, 12, y + 27, accent)
        label(f"#{cut}", 12, y + 54)
        label(f"{timestamps[cut]:.3f} s", 12, y + 80)
        for column, offset in enumerate(range(-2, 3)):
            n = cut + offset
            x = 124 + column * 324
            if n in frames:
                sheet[y:y + 180, x:x + 320] = frames[n]
                label(f"#{n}  {timestamps[n]:.3f} s", x + 8, y + 204, accent if offset == 0 else (232, 232, 232))
            else:
                label("Outside video", x + 8, y + 95)
            if offset == 0:
                cv2.rectangle(sheet, (x, y), (x + 319, y + 179), accent, 2)
    output.write_bytes(cv2.imencode(".png", sheet)[1].tobytes())


def check_videos(paths, sheet_dir):
    import cv2

    sheet_dir.mkdir(parents=True, exist_ok=True)
    print("加载 DINOv2（CUDA，batch=64）", flush=True)
    load_model("cuda")
    for index, path in enumerate(paths, 1):
        print(f"\n{path.name} · A1 逐帧分析", flush=True)
        timestamps = []
        started = perf_counter()
        data = extract_batches(video_batches(cv2, path, timestamps), "cuda")
        _, a1, _ = dino_cuts(data)
        a1_elapsed = perf_counter() - started
        timestamps = np.asarray(timestamps) - timestamps[0]
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(f"视频帧时间无法对齐：{path}")

        print(f"A1 完成（{a1_elapsed:.2f} 秒），开始运行当前仓库 v18", flush=True)
        v18, duration, v18_elapsed = product_cuts(path, timestamps)
        v18_only, a1_only = unique_cuts(v18, a1)
        print_table(("总帧数", "时长（秒）", "v18 耗时（秒）", "A1 耗时（秒）",
                     "v18 切点", "A1 切点", "v18 ≤5 帧间距", "A1 ≤5 帧间距", "v18 独有", "A1 独有"),
                    [(len(timestamps), f"{duration:.2f}", f"{v18_elapsed:.2f}", f"{a1_elapsed:.2f}",
                      len(v18), len(a1), *(sum(b - a <= 5 for a, b in zip(cuts, cuts[1:]))
                                           for cuts in (v18, a1)), len(v18_only), len(a1_only))])
        output = sheet_dir / f"{index:02d}_{path.stem}.png"
        write_sheet(cv2, path, output, timestamps, (v18_only, a1_only))
        print(f"拼图 {output}", flush=True)


def load_cases():
    old = read(ROOT / "experiments/shot_audit/frozen-windows.json")
    p3_dir = V20 / "experiments/contour_reveal"
    p3 = read(p3_dir / "results/holdout-all.json") + read(p3_dir / "external-final.json")
    blind = {}
    for row in read(V21 / "experiments/v21/results/new_manifest.json"):
        film = row["work"]
        case = blind.setdefault(film, dict(id=film, sha256=row["source_sha"], windows=[]))
        case["windows"].append(row["window"])
    for cache, cases in ((ROOT / "output/v19-inputs", old), (V20 / "output/p3-cache", p3),
                         (V21 / "output/v21-blind", blind.values())):
        for case in cases:
            yield case, cache / case["id"]


def frame_list(frames):
    return ", ".join(map(str, frames)) or "—"


def short_hit(result, first, last):
    pairs = result.pairs
    return first in pairs and last in pairs and max(first, pairs[first]) < min(last, pairs[last])


def report(rows):
    old = [(film, window, scores) for film, window, scores in rows if film in FILMS]
    hard = [row for row in old if row[1]["group"] == "hard"]
    ordinary = [row for row in old if row[1]["group"] == "ordinary"]
    cm3 = [row for row in hard if row[0] == "layers" and row[1]["name"] == "rotating_multiplane_flythrough"]
    new = [row for row in rows if row[0] not in FILMS]
    summary = []

    def add(label, group):
        if group:
            totals = np.sum([[s.counts for s in scores] for _, _, scores in group], axis=0)
            summary.append((f"{label}（{len(group)} 窗）", *(metrics(counts) for counts in totals)))

    add("旧片 · 困难", hard)
    add("旧片 · 常规", ordinary)
    if cm3:
        summary.append(("CM3 误切", *(s.counts[1] for s in cm3[0][2])))
    short_inserts = [[short_hit(s, first, last) for s in scores]
                     for film, first, last in INSERTS for name, window, scores in old
                     if name == film and first in window["cuts"] and last in window["cuts"]]
    if short_inserts:
        summary.append(("旧片 · 短插命中",
                        *(f"{sum(hits)}/{len(short_inserts)}" for hits in zip(*short_inserts))))
    add("全部八部补测合计", new)
    add("历史留出四片合计", [row for row in new if row[0] in HISTORICAL_HOLDOUT])
    add("全部窗口合计", rows)
    for film, window, scores in new:
        if film == "airwait" and window.get("single_inserts"):
            truth = set(window["cuts"])
            exact = [sorted(truth.intersection(s.found)) for s in scores]
            summary.append((f"《空待》{min(truth)}–{max(truth)} 精确命中",
                            *(f"{len(hits)}/{len(truth)}（{frame_list(hits)}）" for hits in exact)))

    print("\n对照总表 · TP/FP/FN · P/R/F1（±1 帧一对一，仅统计标注窗口）")
    print_table(("样本", *METHODS), summary)
    gains = []
    misses = []
    for film, window, (_, a0, a1, _) in rows:
        label = f"{film} / {window['name']}"
        before, after = a0.counts[1], a1.counts[1]
        if before > after:
            gains.append((label, before, after, before - after))
        newly_missed = sorted(a0.pairs.keys() - a1.pairs.keys())
        if newly_missed:
            misses.append((label, frame_list(newly_missed)))
    gains.sort(key=lambda row: (-row[-1], row[0]))
    print("\nA1 相比 A0 误切下降最多的 5 窗")
    print_table(("片名 / 窗名", "A0 误切", "A1 误切", "少切"), gains[:5])
    print("\nA1 相比 A0 新增漏切")
    if misses:
        print_table(("片名 / 窗名", "漏切帧"), misses)
    else:
        print("0 处")


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--films", nargs="+", choices=(*FILMS, *P3, *BLIND))
    mode.add_argument("--video", nargs="+", type=Path, help="对比 v18 与 A1 的本地视频")
    parser.add_argument("--sheet-dir", type=Path, help="差异帧拼图输出目录")
    args = parser.parse_args()
    if args.video:
        if args.sheet_dir is None:
            parser.error("--video 需要同时指定 --sheet-dir")
        check_videos([path.resolve() for path in args.video], args.sheet_dir.resolve())
        return
    rows = []
    for case, folder in load_cases():
        film = case["id"]
        if args.films and film not in args.films:
            continue
        meta = read(folder / "meta.json")
        if meta["source"] != case["sha256"]:
            raise ValueError(f"{film}: 缓存视频与标注来源不一致")
        baseline = meta["baseline"]
        data = feature_data(folder / "frames.bgr")
        a0, a1, keep = dino_cuts(data)
        predictions = (baseline, a0, a1, [p for p in baseline if keep[p]])
        rows.extend((film, window, tuple(score(window, cuts) for cuts in predictions))
                    for window in case["windows"])
    report(rows)
    print(f"\n耗时 {perf_counter() - started:.2f} 秒")


if __name__ == "__main__":
    main()
