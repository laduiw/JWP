import unittest

from jwp.methods.jwp import expected_field_fit_count, should_fit_field


class ScheduleTest(unittest.TestCase):
    def test_paper_field_schedule(self) -> None:
        self.assertFalse(should_fit_field(99, 100, 100))
        self.assertTrue(should_fit_field(100, 100, 100))
        self.assertTrue(should_fit_field(1900, 100, 100))
        self.assertEqual(expected_field_fit_count(2000, 100, 100), 19)
