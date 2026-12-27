import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from decoding import phoneme_decoder


class PhonemeCacheTests(unittest.TestCase):
    def write_epochs(self, root, value):
        sub_dir = root / "sub-01"
        sub_dir.mkdir(parents=True)
        (root / "epochs_info.json").write_text(json.dumps({"times": phoneme_decoder.CENTERS.tolist()}))
        x_path = sub_dir / "sub-01_ses-0_task-0_phonemes_X.npy"
        np.save(x_path, np.full((1, 2, len(phoneme_decoder.CENTERS)), value, dtype=np.float32))
        pd.DataFrame({"subject": ["01"], "session": ["0"], "task": ["0"]}).to_csv(
            sub_dir / "sub-01_ses-0_task-0_phonemes_labels.tsv", sep="\t", index=False
        )

    def test_cache_is_invalidated_when_epochs_dir_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            epochs_a = tmp / "epochs_a"
            epochs_b = tmp / "epochs_b"
            cache = tmp / "cache"
            self.write_epochs(epochs_a, 1.0)
            self.write_epochs(epochs_b, 7.0)

            first, _ = phoneme_decoder.binned_subject(epochs_a, "01", cache)
            second, _ = phoneme_decoder.binned_subject(epochs_b, "01", cache)

            self.assertTrue(np.all(first == 1.0))
            self.assertTrue(np.all(second == 7.0))


if __name__ == "__main__":
    unittest.main()
