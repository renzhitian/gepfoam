import os
import subprocess
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


class TestExamples(unittest.TestCase):
    def test_demo_scripts_run_from_their_own_directories(self):
        demos = [
            ("examples/demo/scalar_regression", "scalar_regression.py", "R2 score:", 60),
            ("examples/demo/dimensional_regression", "dimensional_regression.py", "R2 score:", 60),
            ("examples/demo/tensorial_regression", "tensorial_regression.py", "R2 score:", 60),
            ("examples/demo/organism_regression", "organism_regression.py", "k test R2 score:", 60),
            ("examples/demo/polynomial_regression", "demo.py", "GEP R2 score:", 60),
            ("examples/demo/nsga2", "nsga2_demo.py", "GEP Pareto front size:", 300),
        ]

        for rel_dir, script_name, expected, timeout in demos:
            with self.subTest(script=script_name):
                env = os.environ.copy()
                env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
                if script_name == "nsga2_demo.py":
                    env["GEPFOAM_DEMO_SMOKE"] = "1"
                result = subprocess.run(
                    [sys.executable, script_name],
                    cwd=REPO_ROOT / rel_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=True,
                )
                self.assertIn(expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
