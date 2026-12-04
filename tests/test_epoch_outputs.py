import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from preprocessing.epoch_meg_masc import recording_outputs_complete


class RecordingOutputsCompleteTest(unittest.TestCase):
    def write_pair(self, out, rec, kind, n_trials=2, n_labels=2):
        rec_dir = out / "sub-01"
        rec_dir.mkdir(parents=True, exist_ok=True)
        np.save(rec_dir / f"{rec}_{kind}_X.npy", np.zeros((n_trials, 3, 4), dtype=np.float32))
        with (rec_dir / f"{rec}_{kind}_labels.tsv").open("w") as f:
            f.write("subject\tsession\n")
            for _ in range(n_labels):
                f.write("01\t0\n")

    def test_complete_outputs_can_be_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "epochs_info.json").write_text(json.dumps({"times": [0.0]}))
            rec = "sub-01_ses-0_task-0"
            self.write_pair(out, rec, "words")

            self.assertTrue(recording_outputs_complete(out, "01", rec, ["words"]))

    def test_missing_info_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rec = "sub-01_ses-0_task-0"
            self.write_pair(out, rec, "words")

            self.assertFalse(recording_outputs_complete(out, "01", rec, ["words"]))

    def test_missing_label_file_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "epochs_info.json").write_text(json.dumps({"times": [0.0]}))
            rec = "sub-01_ses-0_task-0"
            self.write_pair(out, rec, "words")
            (out / "sub-01" / f"{rec}_words_labels.tsv").unlink()

            self.assertFalse(recording_outputs_complete(out, "01", rec, ["words"]))

    def test_mismatched_label_count_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "epochs_info.json").write_text(json.dumps({"times": [0.0]}))
            rec = "sub-01_ses-0_task-0"
            self.write_pair(out, rec, "words", n_trials=2, n_labels=1)

            self.assertFalse(recording_outputs_complete(out, "01", rec, ["words"]))


if __name__ == "__main__":
    unittest.main()
