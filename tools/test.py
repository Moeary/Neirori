import os
import shutil
import subprocess
import sys

if os.environ.get("PIXI_ENVIRONMENT_NAME") == "web":
    subprocess.run(
        ["pixi", "run", "-e", "default", "python", "tools/fixtures.py"], check=True
    )
    for cmd in [["install", "--frozen-lockfile"], ["build"], ["test"]]:
        subprocess.run([shutil.which("pnpm"), "--dir", "web", *cmd], check=True)
else:
    import tempfile

    os.makedirs("artifacts", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as d:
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
                    os.path.join(d, "pytest"),
                ]
            )
        )
