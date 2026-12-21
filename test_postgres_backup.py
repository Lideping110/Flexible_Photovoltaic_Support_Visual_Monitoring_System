import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import postgres_backup as archives


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dump = self.enterContext(patch.object(archives, 'dump', side_effect=lambda p: p.write_bytes(b'archive')))
        self.restore = self.enterContext(patch.object(archives, 'run'))

    def test_daily_only_reuses_verified_archives(self):
        first = archives.backup(self.root, daily=True)
        self.assertEqual(first, archives.backup(self.root, daily=True))
        self.dump.assert_called_once()
        (first / 'managed.dump').write_bytes(b'cut')
        with self.assertRaises(ValueError):
            archives.verify(first)
        self.assertNotEqual(first, archives.backup(self.root, daily=True))
        self.assertEqual(self.dump.call_count, 2)

    def test_restore_failure_does_not_publish(self):
        self.restore.side_effect = RuntimeError('invalid archive')
        with self.assertRaises(RuntimeError):
            archives.backup(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_retention_only_removes_owned_daily_archives(self):
        from datetime import datetime, timedelta
        now = datetime.now()
        def make(age):
            folder = self.root / (now - timedelta(days=age)).strftime(archives.STAMP)
            folder.mkdir()
            for name in ('sha256.txt', 'managed.dump', archives.MARK):
                (folder / name).write_bytes(b'daily')
            return folder
        keep = [make(age) for age in range(40, 47)]
        old = make(47)
        manual = make(48)
        (manual / archives.MARK).unlink()
        extra = make(49)
        (extra / 'other').touch()
        archives.prune(self.root, now)
        self.assertFalse(old.exists())
        self.assertTrue(all(p.exists() for p in [*keep, manual, extra]))
