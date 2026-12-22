"""Copy a quiescent managed SQLite catalogue to an empty PostgreSQL runtime schema."""
import argparse
import hashlib
import sqlite3
from pathlib import Path

from route_service import ACTIVE, SCHEMA
from utils.managed_db import Database, postgres_enabled
from utils.result_store import SCHEMA as ALARM_SCHEMA

TABLES = ('routes', 'archived_routes', 'baseline_versions', 'analysis_tasks', 'camera_labels', 'analysis_parameters', 'sources', 'runs', 'cleared_runs', 'results', 'assets', 'managed_alarm_jobs', 'managed_alarm_active', 'current_snapshots', 'alarm_actions')
OPTIONAL = {'cleared_runs', 'archived_routes', 'baseline_versions', 'analysis_tasks', 'camera_labels', 'analysis_parameters', 'managed_alarm_jobs', 'managed_alarm_active', 'current_snapshots', 'alarm_actions'}  # Older SQLite installations.


def inspect_source(source):
    if source.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
        raise ValueError('SQLite 完整性检查未通过')
    available = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    missing = set(TABLES) - OPTIONAL - available
    if missing:
        raise ValueError('缺少受管业务表：' + ', '.join(sorted(missing)))
    if source.execute('SELECT 1 FROM runs WHERE ended IS NULL OR status IN (?,?,?) LIMIT 1', ACTIVE).fetchone():
        raise ValueError('SQLite 仍有未结束任务，停止任务并核对运行状态后再迁移')
    if source.execute('PRAGMA foreign_key_check').fetchone():
        raise ValueError('SQLite 外键检查未通过')
    if source.execute('''SELECT 1 FROM runs r LEFT JOIN routes v ON v.id=r.route AND v.version=r.version
                         WHERE v.id IS NULL LIMIT 1''').fetchone():
        raise ValueError('存在找不到对应路线版本的运行记录')
    if source.execute('SELECT 1 FROM results t LEFT JOIN runs r ON r.id=t.run WHERE r.id IS NULL LIMIT 1').fetchone():
        raise ValueError('存在找不到运行记录的分析结果')
    for content, checksum in source.execute('SELECT content,checksum FROM assets'):
        if not isinstance(content, bytes) or hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError('基准文件校验失败，请从备份恢复后重试')
    return available


def preflight(path):
    source = sqlite3.connect(Path(path).resolve(strict=True).as_uri() + '?mode=ro', uri=True)
    try:
        source.execute('BEGIN')
        available = inspect_source(source)
        counts = {t: source.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
                  for t in TABLES if t in available}
        if 'managed_alarm_jobs' in available:
            counts['pending_alarms'] = source.execute(
                'SELECT count(*) FROM managed_alarm_jobs WHERE processed_at IS NULL').fetchone()[0]
        return counts
    finally:
        source.close()


def migrate(path, *, before_copy=None, after_commit=None, migration_dsn=None):
    if migration_dsn is None and not postgres_enabled():
        raise ValueError('请先设置目标 PostgreSQL 的 PV_POSTGRES_DSN')
    path = Path(path).resolve(strict=True)
    source = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=5)
    try:
        source.execute('BEGIN IMMEDIATE')  # Hold a consistent source and prevent writes during the copy.
        available = inspect_source(source)
        if before_copy:
            before_copy(path)
        db = Database(path, migration_dsn=migration_dsn)
        try:
            with db.transaction():
                db.lock_write('schema')
                db.schema(SCHEMA + ALARM_SCHEMA)
                # Block concurrent runtime inserts while checking emptiness and importing.
                db.execute('LOCK TABLE ' + ','.join(TABLES) + ' IN ACCESS EXCLUSIVE MODE')
                if any(db.execute(f'SELECT 1 FROM {t} LIMIT 1').fetchone() for t in TABLES):
                    raise ValueError('目标 pv_managed 不是空库；拒绝覆盖或合并')
                counts = {}
                for table in TABLES:
                    counts[table] = 0
                    if table not in available and table in OPTIONAL:
                        continue
                    rows = source.execute(f'SELECT * FROM {table}')
                    with db.raw.cursor() as cur, cur.copy(f'COPY {table} FROM STDIN') as copy:
                        for row in rows:
                            copy.write_row(row)
                            counts[table] += 1
                    if db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] != counts[table]:
                        raise ValueError(f'{table} 行数校验失败')
                max_id = db.execute('SELECT COALESCE(MAX(id),0) FROM results').fetchone()[0]
                db.execute("SELECT setval(pg_get_serial_sequence('results','id'), ?, ?)", (max(max_id, 1), max_id > 0))
            if after_commit:
                after_commit(counts)
            return counts
        finally:
            db.close()
    finally:
        # No source writes; ending the transaction releases the reserved lock.
        source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sqlite', required=True, type=Path)
    parser.add_argument('--check-only', action='store_true', help='只读检查 SQLite，不连接 PostgreSQL')
    args = parser.parse_args()
    result = preflight(args.sqlite) if args.check_only else migrate(args.sqlite)
    for name, count in result.items():
        print(f'{name}: {count}')


if __name__ == '__main__':
    main()
