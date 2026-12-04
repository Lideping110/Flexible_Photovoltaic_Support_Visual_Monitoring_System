# -*- coding: utf-8 -*-
"""四门控频率分析 — 本地 Web 服务（标准库 + numpy；xlsx 子表读取按需用 openpyxl），front / back 双传感器。

启动（在项目根目录执行，用项目 .venv）：
    .venv/Scripts/python.exe sensor_data/accelerometer/gate_server.py --port 8766
    # 标定自动生效：同目录 wt901_front.json / wt901_back.json 自动加载；也可显式指定
    ... --calib-front wt901_front.json --calib-back wt901_back.json
然后浏览器打开 http://127.0.0.1:8766

接口：
    GET  /                       前端页面（左右两栏：front / back）
    GET  /api/defaults           front/back 各自默认参数（已按标定覆盖） + 标定元信息 + 示例文件
    GET  /api/calib?side=front   指定侧完整标定文件
    GET  /api/sample?name=...    读取目录内白名单示例（data_0.csv / data_0.txt）
    POST /api/workbook           {content_b64, filename} -> xlsx 工作表名列表
    POST /api/sheet              {content_b64, sheet} -> 指定子表转成的 CSV 文本
    POST /api/columns            {content} -> 可解析的数值列
    POST /api/calib/validate     {content(JSON文本)} -> 校验标定并返回可回填参数
    POST /api/analyze            {content, filename, axis, side, params, calib?} -> 完整分析结果
    POST /api/analyze_range      {side, t0, t1} -> 上一次分析缓存中该区间按 window_s 分窗的结果
    POST /api/series_range       {side, t0, t1} -> 该区间原始采样点（供曲线局部放大）
只绑定 127.0.0.1；上传内容不落盘、不执行；示例文件走白名单，禁止路径穿越。
标定加载只做校验与告警，不因告警而拒启动（现场不能因少填一项整链停摆）。
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frequency_gate as fg  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE_WHITELIST = {"data_0.csv", "data_0.txt"}
MAX_WORKBOOK_BYTES = 64 * 1024 * 1024
MAX_SERIES_POINTS = 20000

# 服务进程只读的标定状态；ThreadingHTTPServer 下仅并发读取，不写入
# front / back 两个传感器各一份标定，互不影响
ACTIVE: dict = {"front": None, "back": None}

# 最近一次完整分析的解析产物（每个 side 一份），供 /api/analyze_range 切片复用。
# 只存等间隔 numpy 序列与参数，不存原始文本；重新分析会覆盖。
ANALYSIS_CACHE: dict = {"front": None, "back": None}
CACHE_LOCK = threading.Lock()


def _load_one(path: str) -> dict:
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    with open(full, "r", encoding="utf-8") as fh:
        calib = json.load(fh)
    _, meta = fg.load_calibration(calib)
    defaults = fg.merge_params({"calib": calib})
    defaults.pop("_calib", None)          # 前端 fillForm 只认 PARAM_KEYS
    return {"calib_path": full, "calib": calib, "defaults": defaults, "meta": meta}


def setup_calibrations(front: str | None = None, back: str | None = None) -> None:
    """加载 front / back 两份标定；未指定时自动探测同目录 wt901_front.json / wt901_back.json。"""
    for side, path, auto_name in (
        ("front", front, "wt901_front.json"),
        ("back", back, "wt901_back.json"),
    ):
        if not path:
            auto = os.path.join(ROOT, auto_name)
            path = auto if os.path.isfile(auto) else None
        if not path:
            print(f"[{side}] 未发现标定文件 {auto_name}：使用内置 DEFAULTS")
            ACTIVE[side] = None
            continue
        try:
            info = _load_one(path)
            ACTIVE[side] = info
            s = info["meta"].get("sensor") or {}
            print(f"[{side}] 已加载标定 {s.get('id')} / {s.get('model')} | "
                  f"本底 {info['meta'].get('noise_floor_mg')}mg | "
                  f"有效至 {info['meta'].get('valid_until')}")
            for w in info["meta"].get("warnings") or []:
                print(f"  [{side}标定告警] {w}")
        except Exception as exc:
            print(f"[{side}标定加载失败] {exc}；回退到内置 DEFAULTS")
            ACTIVE[side] = None


def _side_info(side: str) -> dict:
    info = ACTIVE.get(side)
    if info:
        return {"defaults": info["defaults"], "meta": info["meta"],
                "calib_path": info["calib_path"]}
    return {"defaults": dict(fg.DEFAULTS), "meta": None, "calib_path": None}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FrequencyGate/1.0"

    # ------------------------------------------------------------ helpers
    def _send(self, code: int, payload, ctype="application/json; charset=utf-8"):
        if isinstance(payload, str):
            data = payload.encode("utf-8")
        elif isinstance(payload, bytes):
            data = payload
        else:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"请求体不是合法 JSON：{exc}") from exc

    def _error(self, exc: Exception):
        self._send(500, {"error": str(exc), "trace": traceback.format_exc(limit=6)})

    def log_message(self, fmt, *args):
        # 只打印错误与关键请求，避免刷屏
        if " 4" in (args[1] if len(args) > 1 else "") or " 5" in (args[1] if len(args) > 1 else ""):
            super().log_message(fmt, *args)

    # ------------------------------------------------------------ GET
    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(ROOT, "gate_ui.html"), "r", encoding="utf-8") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
                return
            if u.path == "/api/defaults":
                samples = [n for n in SAMPLE_WHITELIST
                           if os.path.isfile(os.path.join(ROOT, n))]
                self._send(200, {"param_keys": list(fg.PARAM_KEYS),
                                 "samples": sorted(samples), "root": ROOT,
                                 "front": _side_info("front"),
                                 "back": _side_info("back")})
                return
            if u.path == "/api/calib":
                side = (parse_qs(u.query).get("side") or ["front"])[0]
                info = ACTIVE.get(side)
                if not info:
                    self._send(404, {"error": f"服务未加载 {side} 标定文件"})
                    return
                self._send(200, {"side": side, "calib": info["calib"],
                                 "meta": info["meta"], "path": info["calib_path"]})
                return
            if u.path == "/api/sample":
                name = (parse_qs(u.query).get("name") or [""])[0]
                if name not in SAMPLE_WHITELIST:
                    self._send(403, {"error": "只允许读取目录内的示例文件"})
                    return
                path = os.path.join(ROOT, name)
                if not os.path.isfile(path):
                    self._send(404, {"error": f"示例文件不存在：{name}"})
                    return
                with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
                    self._send(200, {"filename": name, "content": fh.read()})
                return
            if u.path == "/api/health":
                self._send(200, {"ok": True})
                return
            self._send(404, {"error": "not found"})
        except Exception as exc:  # pragma: no cover
            self._error(exc)

    # ------------------------------------------------------------ POST
    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = self._json_body()
            content = body.get("content") or ""
            if u.path == "/api/calib/validate":
                if not content.strip():
                    raise ValueError("标定文件内容为空")
                try:
                    doc = json.loads(content)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"标定文件不是合法 JSON：{exc}") from exc
                cparams, meta = fg.load_calibration(doc)
                defaults = fg.merge_params({"calib": doc})
                defaults.pop("_calib", None)
                self._send(200, {"params": cparams, "defaults": defaults,
                                 "meta": meta, "calib": doc})
                return
            if u.path in ("/api/workbook", "/api/sheet"):
                b64 = body.get("content_b64") or ""
                if not b64.strip():
                    raise ValueError("工作簿内容为空")
                try:
                    raw = base64.b64decode(b64, validate=False)
                except Exception as exc:
                    raise ValueError(f"工作簿内容不是合法 base64：{exc}") from exc
                if len(raw) > MAX_WORKBOOK_BYTES:
                    raise ValueError(f"工作簿超过 {MAX_WORKBOOK_BYTES // 1048576}MB 上限")
                try:
                    import openpyxl
                except ImportError as exc:
                    raise ValueError("服务端未安装 openpyxl，无法解析 xlsx；安装后重启即可") from exc
                try:
                    wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
                except Exception as exc:
                    raise ValueError(f"无法打开工作簿：{exc}") from exc
                try:
                    if u.path == "/api/workbook":
                        self._send(200, {"filename": body.get("filename") or "",
                                         "sheets": list(wb.sheetnames)})
                        return
                    name = str(body.get("sheet") or "")
                    if name not in wb.sheetnames:
                        self._send(400, {"error": f"工作簿中没有子表 {name!r}",
                                         "sheets": list(wb.sheetnames)})
                        return
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    rows = 0
                    for row in wb[name].iter_rows(values_only=True):
                        cells = list(row)
                        while cells and (cells[-1] is None or str(cells[-1]).strip() == ""):
                            cells.pop()
                        if not cells:
                            continue
                        writer.writerow(["" if v is None else v for v in cells])
                        rows += 1
                    self._send(200, {"sheet": name, "rows": max(0, rows - 1),
                                     "content": buf.getvalue(),
                                     "sheets": list(wb.sheetnames)})
                    return
                finally:
                    wb.close()
            if u.path == "/api/columns":
                if not content.strip():
                    raise ValueError("文件内容为空")
                header, data = fg.parse_table(content)
                cols = fg.numeric_columns(header, data)
                default = next((c for c in cols if "加速度Z" in c), cols[0] if cols else "")
                self._send(200, {"axes": cols, "default": default,
                                 "columns": header, "rows": len(data)})
                return
            if u.path == "/api/analyze":
                if not content.strip():
                    raise ValueError("请先上传 csv / txt 文件")
                side = body.get("side") or "front"
                params = dict(body.get("params") or {})
                params["axis"] = body.get("axis") or ""
                # 标定作为基底注入，令运行时指纹校验生效；前端手填值优先级更高
                info = ACTIVE.get(side)
                calib = body.get("calib") or (info["calib"] if info else None)
                if calib and body.get("use_calib", True):
                    params["calib"] = calib
                cache: dict = {}
                res = fg.analyze_text(content, str(body.get("filename") or "upload.csv"),
                                      params, cache=cache)
                with CACHE_LOCK:
                    ANALYSIS_CACHE[side] = cache
                self._send(200, res)
                return
            if u.path == "/api/analyze_range":
                # 区间分析只依赖上一次 /api/analyze 的缓存，不重复上传全文
                side = body.get("side") or "front"
                with CACHE_LOCK:
                    c = ANALYSIS_CACHE.get(side)
                if not c:
                    self._send(409, {"error": "请先对该传感器执行一次完整分析，再框选区间"})
                    return
                try:
                    r0 = float(body.get("t0"))
                    r1 = float(body.get("t1"))
                except (TypeError, ValueError):
                    raise ValueError("区间起止时间 t0 / t1 必须是数字")
                try:
                    res = fg.analyze_range_series(c["t"], c["y"], c["fs"], c["params"],
                                                  c["noise_floor"], c["other_axes"], r0, r1)
                except ValueError as exc:
                    self._send(400, {"error": str(exc)})
                    return
                res["meta"] = {
                    "filename": c["filename"], "axis": c["axis"], "unit": c["unit"],
                    "fs": round(float(c["fs"]), 4),
                    "params": {k: c["params"][k] for k in fg.PARAM_KEYS},
                }
                self._send(200, res)
                return
            if u.path == "/api/series_range":
                # 点击明细行时取该段原始采样点，供时程曲线局部放大
                side = body.get("side") or "front"
                with CACHE_LOCK:
                    c = ANALYSIS_CACHE.get(side)
                if not c:
                    self._send(409, {"error": "请先对该传感器执行一次完整分析，再查看局部时程"})
                    return
                try:
                    r0 = float(body.get("t0"))
                    r1 = float(body.get("t1"))
                except (TypeError, ValueError):
                    raise ValueError("区间起止时间 t0 / t1 必须是数字")
                a, b = (r0, r1) if r0 <= r1 else (r1, r0)
                rel = np.asarray(c["t"], dtype=float) - float(c["t"][0])
                idx = np.nonzero((rel >= a) & (rel <= b))[0]
                if idx.size == 0:
                    self._send(400, {"error": "该区间内没有采样点"})
                    return
                if idx.size > MAX_SERIES_POINTS:
                    pick = np.linspace(0, idx.size - 1, MAX_SERIES_POINTS).astype(int)
                    idx = idx[pick]
                yy = np.asarray(c["y"], dtype=float)[idx]
                self._send(200, {
                    "axis": c["axis"], "unit": c["unit"], "n": int(idx.size),
                    "t": [round(float(v), 4) for v in rel[idx]],
                    "y": [round(float(v), 5) for v in yy],
                })
                return
            self._send(404, {"error": "not found"})
        except Exception as exc:  # pragma: no cover
            self._error(exc)


def main() -> int:
    ap = argparse.ArgumentParser(description="四门控频率分析本地服务（front/back 双传感器）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--calib-front", default="",
                    help="front 标定 JSON；留空自动探测 wt901_front.json")
    ap.add_argument("--calib-back", default="",
                    help="back 标定 JSON；留空自动探测 wt901_back.json")
    args = ap.parse_args()
    setup_calibrations(args.calib_front or None, args.calib_back or None)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"四门控频率分析服务已启动： http://{args.host}:{args.port}")
    print(f"数据目录：{ROOT}")
    for side in ("front", "back"):
        info = ACTIVE.get(side)
        if info:
            print(f"标定[{side}]：{info['calib_path']}")
    print("按 Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
