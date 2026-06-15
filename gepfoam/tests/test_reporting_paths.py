import unittest

from pathlib import Path

from gepfoam.support.paths import (
    evolution_variant_dir,
    reporting_file_path,
    reporting_stage_dir,
)


class TestReportingPaths(unittest.TestCase):
    def test_variant_dir(self):
        self.assertEqual(evolution_variant_dir(False, False), "basic")
        self.assertEqual(evolution_variant_dir(False, True), "linear_scaling")
        self.assertEqual(evolution_variant_dir(True, False), "optimizer")
        self.assertEqual(evolution_variant_dir(True, True), "optimizer_linear_scaling")

    def test_reporting_file_path(self):
        path = reporting_file_path(
            "output_tensor/",
            "offline",
            "tree.pdf",
            local_optimizer=True,
            linear_scaling=False,
        )
        self.assertEqual(path, "output_tensor/offline/optimizer/tree.pdf")

    def test_reporting_file_path_rejects_unknown_stage(self):
        with self.assertRaises(ValueError):
            reporting_file_path(
                "output_tensor/",
                "unsupported_stage",
                "tree.pdf",
                local_optimizer=False,
                linear_scaling=False,
            )

    def test_reporting_stage_dir(self):
        self.assertEqual(
            reporting_stage_dir(
                "output_tensor/",
                "offline",
                local_optimizer=False,
                linear_scaling=True,
            ),
            Path("output_tensor/offline/linear_scaling"),
        )

    def test_reporting_stage_dir_rejects_non_offline_stage(self):
        with self.assertRaises(ValueError):
            reporting_stage_dir(
                "output_tensor/",
                "external",
                local_optimizer=False,
                linear_scaling=True,
            )


if __name__ == "__main__":
    unittest.main()
