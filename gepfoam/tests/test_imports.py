import importlib
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


class TestImports(unittest.TestCase):
    def test_core_imports(self):
        modules = [
            "gepfoam",
            "gepfoam.estimators",
            "gepfoam.algorithms.basic",
            "gepfoam.algorithms.copt",
            "gepfoam.algorithms.local_optimizer",
            "gepfoam.support.paths",
        ]
        for module_name in modules:
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertIsNotNone(module)
                module_file = getattr(module, "__file__", None)
                if module_file is not None:
                    self.assertTrue(Path(module_file).resolve().is_relative_to(REPO_ROOT))


if __name__ == "__main__":
    unittest.main()
