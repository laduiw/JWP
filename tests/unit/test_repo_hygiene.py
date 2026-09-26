import unittest
from pathlib import Path

from scripts.audit_repository import audit

ROOT = Path(__file__).resolve().parents[2]
class RepositoryHygieneTest(unittest.TestCase):
    def test_repository_audit(self) -> None:
        self.assertEqual(audit(ROOT), [])
