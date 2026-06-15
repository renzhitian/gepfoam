import tempfile
import unittest
from pathlib import Path

from gepfoam.support.checkpoints import (
    checkpoint_generation,
    generation_checkpoint_path,
    latest_generation_checkpoint,
)


class TestCheckpoints(unittest.TestCase):
    def test_checkpoint_generation_uses_final_underscore_field(self):
        self.assertEqual(checkpoint_generation("tensor_100_42.pickle"), 42)

    def test_checkpoint_generation_rejects_bad_name(self):
        with self.assertRaises(ValueError):
            checkpoint_generation("tensor_latest.pickle")

    def test_latest_generation_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            older = folder / "tensor_100_2.pickle"
            newer = folder / "tensor_100_10.pickle"
            older.touch()
            newer.touch()

            self.assertEqual(
                latest_generation_checkpoint(folder, "tensor_100_*.pickle"),
                newer,
            )

    def test_latest_generation_checkpoint_can_ignore_bad_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            good = folder / "tensor_8_3.pickle"
            bad = folder / "tensor_8_latest.pickle"
            good.touch()
            bad.touch()

            self.assertEqual(
                latest_generation_checkpoint(
                    folder,
                    "tensor_8_*.pickle",
                    ignore_bad_names=True,
                ),
                good,
            )

    def test_generation_checkpoint_path(self):
        self.assertEqual(
            generation_checkpoint_path("./checkpoints_tensor", "tensor", 100, 7),
            Path("checkpoints_tensor/tensor_100_7.pickle"),
        )


if __name__ == "__main__":
    unittest.main()
