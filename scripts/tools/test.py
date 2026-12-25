"""Run the Python tests without writing test caches into the package."""

import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = root / "artifacts"
out.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=out) as folder:
    sys.exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-q",
                "--basetemp",
                str(Path(folder) / "pytest"),
                *sys.argv[1:],
            ],
            cwd=root,
        )
    )
