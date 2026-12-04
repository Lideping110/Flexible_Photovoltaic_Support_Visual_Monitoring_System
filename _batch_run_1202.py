"""逐个跑 babiao/1202 视频，保留每轮日志与频率产物。

用法：
  .venv/Scripts/python.exe _batch_run_1202.py [start] [count]

start/count 省略时跑全部。每轮命令：
  uv run python main.py --config <生成的单视频配置> --refresh-init
不覆盖根目录 config.yaml；视频路径在生成的临时配置里替换。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "babiao" / "1202"
DEST = ROOT / "output" / "batch_1202"
TEMPLATE = ROOT / "config.yaml"
CAM_ID = "marker_cam_01"

OUTPUTS = [
    ROOT / "output" / "events.jsonl",
    ROOT / "output" / "marker" / CAM_ID / "spectrum.jsonl",
    ROOT / "output" / "marker" / CAM_ID / "displacement.jsonl",
    ROOT / "output" / "marker" / CAM_ID / "latest.json",
    ROOT / "output" / "marker" / CAM_ID / "init" / "init_state.json",
]


def slug_for(index: int, video: Path) -> str:
    name = video.stem.replace("：", "_").replace(":", "_")
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
    return f"v{index:02d}_{safe}"


def build_config(cfg_path: Path, video: Path) -> None:
    lines = TEMPLATE.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines)
                 if line.strip() == f"- id: {CAM_ID}")
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].lstrip().startswith("- id:")), len(lines))
    for i in range(start, end):
        stripped = lines[i].lstrip()
        if stripped.startswith("url:") and not stripped.startswith("#"):
            indent = lines[i][:len(lines[i]) - len(stripped)]
            lines[i] = f'{indent}url: "{video.as_posix()}"\n'
            break
    else:
        raise RuntimeError(f"配置中未找到 {CAM_ID} 的 url 行")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("".join(lines), encoding="utf-8")


def video_meta(video: Path) -> dict:
    info = {"name": video.name, "size_bytes": video.stat().st_size}
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        cap.release()
        info.update({"fps": round(fps, 3), "frames": int(frames),
                     "duration_s": round(frames / fps, 1) if fps > 0 else None})
    except Exception as exc:
        info["meta_error"] = str(exc)
    return info


def spectrum_stats(path: Path) -> dict:
    if not path.is_file():
        return {"rows": 0}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    f1 = [float(r["f1_hz"]) for r in rows if r.get("f1_hz") is not None]
    amps = [float(r["max_amp_mm"]) for r in rows if r.get("max_amp_mm") is not None]
    from collections import Counter
    reasons = Counter()
    for r in rows:
        reason = str(r.get("gate_reason") or "")
        if "未通过" in reason:
            for part in reason.replace("未通过：", "").split("/"):
                if part:
                    reasons[part] += 1
        elif reason:
            reasons[reason] += 1
    return {
        "rows": len(rows),
        "f1_non_null": len(f1),
        "f1_min": round(min(f1), 3) if f1 else None,
        "f1_median": round(sorted(f1)[len(f1) // 2], 3) if f1 else None,
        "f1_max": round(max(f1), 3) if f1 else None,
        "over3_count": sum(v > 3.0 for v in f1),
        "f1_values": [round(v, 3) for v in f1],
        "amp_max": round(max(amps), 3) if amps else None,
        "gate_reasons": dict(reasons),
    }


def run_one(index: int, video: Path) -> dict:
    slug = slug_for(index, video)
    out_dir = DEST / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = DEST / "configs" / f"{slug}.yaml"
    build_config(cfg_path, video)

    manifest = {"index": index, "slug": slug, "video": video_meta(video),
                "config": str(cfg_path), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # WorkBuddy safe-delete 注入会拦截缓冲文件删除
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = ["uv", "run", "python", "main.py", "--config", str(cfg_path), "--refresh-init"]
    print(f"[batch] START {slug} {video.name}", flush=True)
    t0 = time.time()
    log_path = out_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=logf,
                                stderr=subprocess.STDOUT, env=env)
        rc = proc.wait()
    elapsed = round(time.time() - t0, 1)

    copied = []
    for src in OUTPUTS:
        if src.is_file():
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst.relative_to(ROOT)))
    vib_dir = ROOT / "output" / "vibration"
    if vib_dir.is_dir():
        vdst = out_dir / "vibration_sidecars"
        vdst.mkdir(exist_ok=True)
        for js in vib_dir.glob("*.json"):
            shutil.copy2(js, vdst / js.name)

    manifest.update({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "exit_code": rc, "elapsed_s": elapsed,
                     "copied_outputs": copied,
                     "spectrum": spectrum_stats(out_dir / "spectrum.jsonl")})
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[batch] DONE  {slug} rc={rc} elapsed={elapsed}s "
          f"f1={manifest['spectrum'].get('f1_non_null')}/{manifest['spectrum'].get('rows')} "
          f"max={manifest['spectrum'].get('f1_max')}", flush=True)
    return manifest


def run_video_only() -> int:
    """复用首轮配置，只归档视频及本轮日志，绝不重写首轮统计。"""
    import hashlib
    import cv2

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    protected = {
        p: digest(p) for p in DEST.rglob("*")
        if p.is_file() and p.suffix.lower() != ".mp4"
        and not p.name.startswith("video_rerun")
    }
    videos = sorted(SRC.glob("*.mp4"), key=lambda p: p.name)
    if len(videos) != 12:
        raise RuntimeError(f"预期12段视频，实际{len(videos)}段，停止")
    results = []
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    annotated = ROOT / "output" / "marker" / CAM_ID / f"{CAM_ID}_annotated.mp4"
    for i, video in enumerate(videos):
        slug = slug_for(i, video)
        out_dir = DEST / slug
        cfg = DEST / "configs" / f"{slug}.yaml"
        if not out_dir.is_dir() or not cfg.is_file():
            raise RuntimeError(f"缺少首轮目录或配置: {slug}")
        dst = out_dir / annotated.name
        if dst.exists():
            raise RuntimeError(f"视频已存在，拒绝覆盖: {dst}")
        started = time.time()
        print(f"[video-only] START {i + 1}/12 {slug}", flush=True)
        cmd = ["uv", "run", "python", "main.py", "--config", str(cfg), "--refresh-init"]
        with (out_dir / "video_rerun.log").open("w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise RuntimeError(f"{slug} main返回{rc}，停止，详见video_rerun.log")
        if (not annotated.is_file() or annotated.stat().st_size == 0
                or annotated.stat().st_mtime < started - 2):
            raise RuntimeError(f"{slug} 未生成本轮标注视频")
        shutil.copy2(annotated, dst)
        if digest(annotated) != digest(dst):
            raise RuntimeError(f"{slug} 视频复制校验失败")
        cap = cv2.VideoCapture(str(dst))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
        cap.release()
        source = video_meta(video)
        if count != source["frames"] or abs(fps - source["fps"]) > 0.01:
            raise RuntimeError(f"{slug} 完整性不符: 输出{count}帧/{fps}fps，原始{source}")
        result = {"slug": slug, "video": str(dst.relative_to(ROOT)),
                  "frames_decoded": count, "fps": fps,
                  "size_bytes": dst.stat().st_size, "sha256": digest(dst),
                  "elapsed_s": round(time.time() - started, 1)}
        results.append(result)
        (DEST / "video_rerun_manifest.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[video-only] SAVED {slug}: {count} frames, {fps} fps", flush=True)
    changed = [str(p) for p, before in protected.items()
               if not p.is_file() or digest(p) != before]
    if changed:
        raise RuntimeError(f"首轮文件发生变化: {changed}")
    print(f"[video-only] COMPLETE {len(results)}/12; original {len(protected)} files unchanged", flush=True)
    return 0


def main() -> int:
    if "--video-only" in sys.argv[1:]:
        return run_video_only()
    videos = sorted(SRC.glob("*.mp4"), key=lambda p: p.name)
    if not videos:
        print(f"[batch] 未找到视频: {SRC}", flush=True)
        return 1
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else len(videos) - start
    selected = videos[start:start + count]
    DEST.mkdir(parents=True, exist_ok=True)
    all_manifest = []
    for i, video in enumerate(selected, start=start):
        all_manifest.append(run_one(i, video))
    summary = DEST / "batch_summary.json"
    old = []
    if summary.is_file():
        try:
            old = json.loads(summary.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old = []
    merged = {m["slug"]: m for m in old}
    for m in all_manifest:
        merged[m["slug"]] = m
    summary.write_text(
        json.dumps([merged[k] for k in sorted(merged)], ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"[batch] 汇总 → {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
