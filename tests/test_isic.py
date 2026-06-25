import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.shortcut_mitigation.dataset.isic import get_isic


class TestISICDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

        Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(self.root / "ISIC_0000000.jpg")

        metadata = pd.DataFrame(
            [
                {
                    "isic_id": "ISIC_0000000.jpg",
                    "benign_malignant": 0,
                    "patches": 0,
                    "split": 0,
                }
            ]
        )
        metadata.to_csv(self.root / "metadata_train_test_split.csv", index=False)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_get_isic_rejects_invalid_split(self) -> None:
        with self.assertRaises(ValueError):
            get_isic(str(self.root), split="invalid")

    def test_dataset_returns_a_sample(self) -> None:
        dataset = get_isic(str(self.root), split="train", preprocessing=False)
        sample = dataset[0]

        self.assertEqual(len(sample), 5)
        self.assertEqual(sample[1], 0)
        self.assertEqual(sample[2], 0)
        self.assertEqual(sample[3], 0)
        self.assertEqual(sample[4], 0)


if __name__ == "__main__":
    unittest.main()
