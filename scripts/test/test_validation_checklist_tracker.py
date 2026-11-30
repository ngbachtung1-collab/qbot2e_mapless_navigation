import tempfile
import unittest
from pathlib import Path

from validation_checklist_tracker import parse_checklist, resolve_item, synchronize


class ValidationChecklistTrackerTests(unittest.TestCase):
    def test_parse_and_preserve_updates_across_sync(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checklist = root / "checklist.md"
            state_path = root / "state.json"
            checklist.write_text("# A\n- [ ] First\n## B\n- [x] Second\n", encoding="utf-8")
            digest, items = parse_checklist(checklist)
            self.assertEqual(len(digest), 64)
            self.assertEqual([item["ordinal"] for item in items], [1, 2])
            self.assertFalse(items[0]["source_checked"])
            self.assertTrue(items[1]["source_checked"])

            state = synchronize(checklist, state_path)
            first = resolve_item(state, "1")
            first.update(status="PASS", notes=["checked"], evidence=["run.json"])
            import json
            state_path.write_text(json.dumps(state), encoding="utf-8")
            refreshed = synchronize(checklist, state_path)
            self.assertEqual(resolve_item(refreshed, first["id"])["status"], "PASS")
            self.assertEqual(resolve_item(refreshed, "1")["evidence"], ["run.json"])

    def test_unknown_item_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown checklist item"):
            resolve_item({"items": []}, "99")


if __name__ == "__main__":
    unittest.main()
