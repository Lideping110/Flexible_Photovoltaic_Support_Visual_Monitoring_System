"""Local Windows PostgreSQL archive. Run as the deployment user, never as SYSTEM."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timedelta

from utils.managed_db import local_profile, postgres_dsn, postgres_enabled

STATE = Path(__file__).resolve().parents[1] / 'local_state'
DB = STATE / 'monitoring' / 'monitoring.sqlite3'
DEST = STATE / 'backups' / 'postgres'
BIN = Path(r'C:\Program Files\PostgreSQL\18\bin')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(tool, args, settings=None):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('PG')}
    env.update(settings or {})
    subprocess.run([BIN / (tool + '.exe'), *args], env=env, check=True, timeout=3600,
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def verify(folder):
    archive = folder / 'managed.dump'
    if checksum(archive) != (folder / 'sha256.txt').read_text('ascii').strip():
        raise ValueError('checksum mismatch')
    # Generate SQL to the null device to decompress every data block, without connecting.
    run('pg_restore', ['--exit-on-error', '--file', os.devnull, archive])


def dump(archive):
    from psycopg.conninfo import conninfo_to_dict
    if not postgres_enabled(DB) or not local_profile(DB).is_dir():
        raise RuntimeError('no active profile')
    cfg = conninfo_to_dict(postgres_dsn(DB))
    if (cfg['host'], cfg['dbname'], cfg['user']) != ('127.0.0.1', 'pv_monitor', 'pv_app'):
        raise RuntimeError('unexpected profile')
    run('pg_dump', ['--no-password', '--format=custom', '--schema=pv_managed', '--strict-names',
                    '--lock-wait-timeout=10s', '--file', archive, 'pv_monitor'],
        {'PGHOST': cfg['host'], 'PGPORT': cfg['port'], 'PGUSER': cfg['user'],
         'PGPASSWORD': cfg['password'], 'PGREQUIREAUTH': 'scram-sha-256',
         'PGSSLMODE': 'disable', 'PGCONNECT_TIMEOUT': '5'})


STAMP = '%Y%m%d-%H%M%S-%f'
MARK = 'pv-daily-v1'


def daily_folders(root):
    for folder in sorted(root.glob('20*-*'), reverse=True):
        try:
            date = datetime.strptime(folder.name, STAMP)
            if (date.strftime(STAMP) == folder.name and folder.is_dir() and not folder.is_symlink()
                    and not folder.is_junction() and (folder / MARK).read_bytes() == b'daily'):
                yield folder, date
        except (ValueError, OSError):
            continue


def prune(root, now):
    # Only our marked daily archives. Never touch manual or pre-migration copies.
    for folder, date in list(daily_folders(root))[7:]:
        if date >= now - timedelta(days=30):
            continue
        files = list(folder.iterdir())
        if {p.name for p in files} != {MARK, 'managed.dump', 'sha256.txt'}:
            continue
        if not all(p.is_file() and not p.is_symlink() and p.resolve().parent == folder.resolve() for p in files):
            continue
        for path in files:
            path.unlink()
        folder.rmdir()


def backup(root, daily=False):
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    stamp = now.strftime(STAMP)
    if daily:
        for folder, date in daily_folders(root):
            if date.date() != now.date():
                continue
            try:
                verify(folder)
            except (ValueError, OSError, subprocess.CalledProcessError):
                continue
            prune(root, now)
            return folder
    with tempfile.TemporaryDirectory(dir=root, prefix='.partial-') as tmp:
        stage = Path(tmp)
        archive = stage / 'managed.dump'
        dump(archive)
        (stage / 'sha256.txt').write_text(checksum(archive), encoding='ascii')
        verify(stage)
        if daily:
            (stage / MARK).write_bytes(b'daily')
        stage.rename(root / stamp)
    if daily:
        prune(root, now)
    return root / stamp


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--daily', action='store_true')
    mode.add_argument('--verify', type=Path)
    args = parser.parse_args()
    try:
        if args.verify:
            verify(args.verify)
            print('Archive verified')
        else:
            print('Verified archive:', backup(DEST, args.daily))
    except Exception as exc:
        raise SystemExit(f'Archive operation failed ({type(exc).__name__}). Check deployment user, PostgreSQL 18 and disk space.') from None
