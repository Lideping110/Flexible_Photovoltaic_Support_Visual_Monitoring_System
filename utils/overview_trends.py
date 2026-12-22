"""Overview charts: only committed measurements and joint windows of each run."""
import json
import math
import threading
from collections import OrderedDict

from utils.managed_db import connection
from utils.run_selection import visible_runs


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class Curve:
    """Keep raw samples until the chart fills, then preserve extrema across the full run."""
    def __init__(self):
        self.points = []
        self.reduced = False

    def add(self, ts, value):
        self.points.append((ts, value if finite(value) else None))
        if len(self.points) <= 1500:
            return
        self.reduced = True
        points = sorted(self.points, key=lambda pt: pt[0])
        width = max(points[-1][0] / 240, .001)
        bins = {}
        for pt in points:
            bins.setdefault(int(pt[0] / width), []).append(pt)
        self.points = []
        for group in bins.values():
            valid = [p for p in group if p[1] is not None]
            keep = {group[0], group[-1]}
            if valid:
                keep.add(min(valid, key=lambda p: p[1]))
                keep.add(max(valid, key=lambda p: p[1]))
            if len(valid) != len(group):
                keep.add(next(p for p in group if p[1] is None))
            for point in group:
                if point in keep:
                    self.points.append(point)
                    keep.remove(point)


class RunCurves:
    def __init__(self):
        self.last = 0
        self.series = {}
        self.end = 0

    def add(self, metric, name, ts, value):
        lines = self.series.setdefault(metric, {})
        if name not in lines:
            lines[name] = Curve()
        lines[name].add(ts, value)
        self.end = max(self.end, ts)

    def consume(self, task, ts, row):
        if not finite(ts) or ts < 0:
            return
        if task == 'pole':
            if not row.get('pid'):
                return
            valid = row.get('status') not in ('MISSING', 'INVALID') and row.get('baseline_ready') is not False
            for axis in ('lr', 'fb', 'total'):
                self.add(axis, str(row['pid']), ts, row.get('delta_'+axis+'_deg') if valid else None)
            return
        if row.get('axis') != 'joint':
            return
        span = row.get('span_id') or row.get('pid')
        if not span:
            return
        complete = row.get('complete_window') is not False
        freq = row.get('f1_hz') if complete and row.get('valid') is True else None
        self.add('frequency', str(span), ts, freq if finite(freq) and freq > 0 else None)
        # Window mean vertical displacement from the fixed zero, NOT a held force
        # estimate or the absolute sag of a temperature simulation.
        offsets = row.get('offsets_mm') or []
        sides = row.get('static_valid_sides') or [row.get('static_valid')]*2
        for i, field in enumerate(('low_pid','high_pid')):
            name = row.get(field) or ('低侧','高侧')[i]
            ok = complete and i < len(sides) and sides[i] is True and i < len(offsets)
            self.add('sag', f'{span} / {name}', ts, offsets[i] if ok else None)

    def read(self, db, rid, task):
        kind = 'measurement' if task == 'pole' else 'spectrum'
        high = db.execute('SELECT max(id) FROM results WHERE run=? AND kind=?', (rid, kind)).fetchone()[0] or 0
        if high < self.last:
            self.__init__()
        while self.last < high:
            rows = db.execute('SELECT id,ts,payload FROM results WHERE run=? AND kind=? AND id>? AND id<=? ORDER BY id LIMIT 512',
                              (rid, kind, self.last, high)).fetchall()
            if not rows:
                break
            for pk, ts, raw in rows:
                self.consume(task, ts, json.loads(raw))
                self.last = pk

    def export(self):
        return {metric: [dict(name=name, points=sorted(curve.points, key=lambda p: p[0]))
                         for name,curve in sorted(lines.items())] for metric,lines in self.series.items()}


class OverviewTrends:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.cache = OrderedDict()

    def read(self, recent=False, known=None):
        if type(recent) is not bool or not isinstance(known, (dict,type(None))):
            raise ValueError('趋势图查询参数无效')
        known = known or {}
        # One database snapshot for run identity, route revision and all plotted samples.
        with self.lock, connection(self.path) as db:
            db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY' if db.postgres else 'BEGIN')
            condition = '' if recent else "AND r.status IN ('starting','running','stopping')"
            rows = db.execute(f"""{visible_runs(db)}, ranked AS (
                SELECT r.id,r.route,r.task,r.started,r.status,r.version,
                       row_number() OVER (PARTITION BY r.route ORDER BY r.started DESC,r.id DESC) AS seq
                FROM visible_runs r WHERE NOT EXISTS(SELECT 1 FROM archived_routes a WHERE a.id=r.route) {condition})
                SELECT r.id,r.route,r.task,r.started,r.status,v.config FROM ranked r
                JOIN routes v ON r.route=v.id AND r.version=v.version WHERE r.seq=1
                ORDER BY r.started DESC,r.id DESC""")
            items = []
            for rid, route, task, started, status, config in rows:
                cfg = json.loads(config)
                curves = self.cache.get(rid) or RunCurves()
                curves.read(db, rid, task)
                self.cache[rid] = curves
                self.cache.move_to_end(rid)
                if len(self.cache) > 48:
                    self.cache.popitem(last=False)
                item = dict(run=rid, route=route, task=task, name=cfg.get('name') or route,
                            live=cfg['url']=='@configured' or '://' in cfg['url'], status=status, started=started,
                            world=cfg.get('pole',{}).get('measurement',{}).get('mode')=='world_3d',
                            cursor=curves.last, end=curves.end,
                            reduced=any(c.reduced for lines in curves.series.values() for c in lines.values()))
                if known.get(rid) != curves.last:
                    item['series'] = curves.export()
                items.append(item)
            return {'runs': items}
