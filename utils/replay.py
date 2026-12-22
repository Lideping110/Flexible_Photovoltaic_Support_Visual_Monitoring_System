"""Seekable browser copies of local recordings. Never modify the analysis input."""
import hashlib
import os
from pathlib import Path
import subprocess
import threading
import time


class ReplayCache:
    # Only one encoder per dashboard. Other players poll rather than queueing jobs.
    def __init__(self, directory):
        self.directory = Path(directory)
        self.lock = threading.Lock()
        self.busy = False
        self.failure = None

    def target(self, source):
        stat = source.stat()
        key = f'{source}:{stat.st_size}:{stat.st_mtime_ns}'
        # Not a /media/ extension: only validated run/source endpoints serve these files.
        return self.directory / (hashlib.sha256(key.encode()).hexdigest() + '.avc')

    def prepare(self, source, target):
        with self.lock:
            if target.is_file():
                return True
            if self.failure and self.failure[0] == target and time.monotonic() < self.failure[1]:
                raise ValueError(self.failure[2])
            if not self.busy:
                self.directory.mkdir(parents=True, exist_ok=True)
                self.busy = True
                threading.Thread(target=self._encode, args=(source, target), daemon=True).start()
            return False

    def _encode(self, source, target):
        tmp = target.with_suffix('.tmp')
        error = '兼容视频生成失败，请检查原录像、磁盘空间和 FFmpeg 编码支持。'
        try:
            # Keep recent copies only; a playing file may be locked on Windows.
            used = 0
            for old in sorted(self.directory.glob('*.avc'), key=lambda p: p.stat().st_mtime, reverse=True):
                used += old.stat().st_size
                if used > 2 * 1024**3:
                    try:
                        old.unlink()
                    except OSError:
                        pass
            limit = 2 * 1024**3
            cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-protocol_whitelist', 'file',
                   '-threads', '2', '-i', str(source), '-map', '0:v:0', '-map', '0:a:0?',
                   '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-threads', '2',
                   '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                   '-movflags', '+faststart', '-fs', str(limit), '-f', 'mp4', str(tmp)]
            subprocess.run(cmd, check=True, timeout=1800, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if not 0 < tmp.stat().st_size < limit:
                error = '兼容视频为空或超过 2 GB，请缩短录像后重试。'
            elif self.target(source) == target:
                os.replace(tmp, target)
                error = None
        except FileNotFoundError:
            error = '请确认看板服务可调用 FFmpeg 且原录像仍存在。'
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            with self.lock:
                self.busy = False
                self.failure = (target, time.monotonic() + 5, error) if error else None
