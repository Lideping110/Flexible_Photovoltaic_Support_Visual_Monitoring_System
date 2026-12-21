"""Single-station Windows cutover. Run as the dashboard user, not as a service account."""
import argparse
import getpass
import hashlib
import os
import secrets
import shutil
import sqlite3
import tempfile
import subprocess
import sys
import time
from pathlib import Path

from camera_manager import protect
from utils.managed_db import connection, local_profile
from utils.migrate_managed_postgres import migrate, preflight

SOURCE = Path(__file__).resolve().parents[1] / 'local_state/monitoring/monitoring.sqlite3'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').digest()


def backup(path):
    expected = preflight(path)
    root = path.parent.parent / 'backups'
    root.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='before-postgres-', dir=root))
    print('备份目录:', dest)
    # Online backup incorporates committed WAL pages without copying transient locks.
    src = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    dst = sqlite3.connect(dest / path.name)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    for item in path.parent.rglob('*'):
        if item.relative_to(path.parent).parts[0] in ('postgres.pending', 'postgres.active'):
            continue  # A SQLite snapshot must not carry PostgreSQL activation state.
        if item.is_symlink() or item.is_junction():
            raise ValueError('备份不支持链接目录或文件')
        if item in (path, Path(str(path) + '-wal'), Path(str(path) + '-shm')):
            continue
        target = dest / item.relative_to(path.parent)
        if item.is_dir():
            target.mkdir(exist_ok=True, parents=True)
        else:
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(item, target)
            if digest(item) != digest(target):
                raise ValueError('文件备份校验失败')
    if expected != preflight(dest / path.name):
        raise ValueError('数据库备份校验失败')
    print('备份校验通过:', expected)
    return dest


def deploy(path, password, port=5432):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    active = local_profile(path)
    pending = active.with_name('postgres.pending')
    if 'PV_POSTGRES_DSN' in os.environ or active.exists() or pending.exists():
        raise ValueError('已有连接配置或未完成切换，拒绝覆盖')
    preflight(path)
    args = dict(host='127.0.0.1', port=port, sslmode='disable', connect_timeout=5,
                require_auth='scram-sha-256')
    secret = secrets.token_urlsafe(36)
    dsn = make_conninfo(**args, dbname='pv_monitor', user='pv_app', password=secret)
    with psycopg.connect(**args, dbname='postgres', user='postgres', password=password,
                         autocommit=True) as admin:
        if admin.execute('SHOW listen_addresses').fetchone()[0] not in ('localhost', '127.0.0.1'):
            raise ValueError('请先限制服务仅监听本机并重启')
        if admin.execute("SELECT 1 FROM pg_roles WHERE rolname='pv_app' UNION ALL "
                         "SELECT 1 FROM pg_database WHERE datname='pv_monitor'").fetchone():
            raise ValueError('应用角色或数据库已存在，拒绝覆盖')
        verifier = admin.pgconn.encrypt_password(secret.encode(), b'pv_app', b'scram-sha-256')
        pending.mkdir()
        file = pending / 'connection.dpapi'
        file.write_bytes(protect(dsn.encode()))
        if protect(file.read_bytes(), decrypt=True).decode() != dsn:
            raise ValueError('DPAPI 验证失败')
        admin.execute(sql.SQL('CREATE ROLE pv_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}')
                      .format(sql.Literal(verifier.decode())))
        admin.execute('CREATE DATABASE pv_monitor TEMPLATE template0 ENCODING \'UTF8\'')
        admin.execute('REVOKE ALL ON DATABASE pv_monitor FROM PUBLIC')
        admin.execute('GRANT CONNECT, CREATE ON DATABASE pv_monitor TO pv_app')

    def activate(counts):
        with psycopg.connect(dsn) as check:
            for table, n in counts.items():
                if check.execute(f'SELECT count(*) FROM pv_managed.{table}').fetchone()[0] != n:
                    raise ValueError('提交后复核失败')
            for content, checksum in check.execute('SELECT content,checksum FROM pv_managed.assets'):
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise ValueError('基准文件复核失败')
        pending.rename(active)

    counts = migrate(path, before_copy=backup, after_commit=activate, migration_dsn=dsn)
    with connection(path) as db:
        if not db.postgres or db.execute('SELECT count(*) FROM results').fetchone()[0] != counts['results']:
            raise ValueError('激活后复核失败，保持停写并核查目标库')
    print('本机 PostgreSQL 切换验证通过:', counts)


def service_check():
    check = r"""
    $ErrorActionPreference = 'Stop'
    $svc = Get-CimInstance Win32_Service -Filter "Name='postgresql-x64-18'"
    if ($svc.State -ne 'Running' -or $svc.StartMode -ne 'Auto') {exit 1}
    $tcp = @(Get-NetTCPConnection -State Listen -LocalPort 5432)
    if (@($tcp.OwningProcess | Select-Object -Unique).Count -ne 1) {exit 3}
    $pg = Get-CimInstance Win32_Process -Filter "ProcessId=$($tcp[0].OwningProcess)"
    if ($pg.Name -ne 'postgres.exe' -or $pg.ParentProcessId -ne $svc.ProcessId) {exit 3}
    if (Get-NetTCPConnection -State Listen -LocalPort 8023 -ErrorAction SilentlyContinue) {exit 4}
    if ($tcp.Count -ne 1 -or $tcp[0].LocalAddress -ne '127.0.0.1') {exit 2}
    exit 0
    """
    return subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', check]).returncode


def configure_local(password):
    import psycopg
    with psycopg.connect(host='127.0.0.1', port=5432, user='postgres', dbname='postgres',
                         password=password, sslmode='disable', connect_timeout=5,
                         require_auth='scram-sha-256', autocommit=True) as db:
        if db.execute('SHOW listen_addresses').fetchone()[0] != '*':
            raise ValueError('非默认监听配置，请手动核查')
        if db.execute("SELECT 1 FROM pg_stat_activity WHERE backend_type='client backend' "
                      "AND pid <> pg_backend_pid() LIMIT 1").fetchone():
            raise ValueError('仍有其他数据库连接，请先确认并关闭后再试')
        db.execute("ALTER SYSTEM SET listen_addresses = '127.0.0.1'")
    print('已写入本机监听设置。请在 Windows 服务管理器中重启 postgresql-x64-18。')
    input('重启成功后按回车继续，或按 Ctrl+C 结束。')
    for attempt in range(10):
        status = service_check()
        if status == 0:
            return
        if status == 4:
            break
        time.sleep(1)
    raise SystemExit('服务重启或本机监听检查未通过，未迁移')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configure-local', action='store_true', help='对新装专用实例设置仅本机监听')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise SystemExit('请使用交互式 Windows 终端')
    if ('PV_POSTGRES_DSN' in os.environ or local_profile(SOURCE).exists() or
            local_profile(SOURCE).with_name('postgres.pending').exists()):
        raise SystemExit('已有连接配置或未完成切换，拒绝覆盖')
    status = service_check()
    if status != 0 and not (status == 2 and args.configure_local):
        raise SystemExit('请检查 PostgreSQL 18 服务已自动启动、仅监听 127.0.0.1:5432，且看板已停止')
    print('源库检查:', preflight(SOURCE))
    password = getpass.getpass('请输入安装时设置的 PostgreSQL 管理密码（不回显）: ')
    if not password:
        raise SystemExit('密码不能为空')
    if status == 2:
        configure_local(password)
    print('服务检查通过，开始创建专库、备份和迁移，请勿关闭窗口。')
    deploy(SOURCE, password)


if __name__ == '__main__':
    main()
