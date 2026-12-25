"""Exercise the actual Studio server with and without cross-origin isolation."""

import os
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from threading import Thread

from neirori.serve import make_server

ROOT = Path(__file__).resolve().parents[2]


def main():
    subprocess.run(
        ["pixi", "run", "-e", "default", "python", "-m", "scripts.tools.fixtures"],
        cwd=ROOT,
        check=True,
    )
    env = os.environ.copy()
    with ExitStack() as stack:
        for key, isolated in [("STUDIO_URL", True), ("STUDIO_PLAIN_URL", False)]:
            server = stack.enter_context(make_server(ROOT / "web", isolated=isolated))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            env[key] = f"http://127.0.0.1:{server.server_port}/"
        subprocess.run(
            [shutil.which("pnpm"), "--dir", "neirori/studio", "test"],
            cwd=ROOT,
            check=True,
            env=env,
        )


if __name__ == "__main__":
    main()
