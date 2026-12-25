"""Build an uploadable static Space. Never contacts or writes to the Hub."""

import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def pack():
    subprocess.run(["pixi", "run", "-e", "web", "build"], cwd=root, check=True)
    dest = root / "hf_release" / "space"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "space"
        shutil.copytree(root / "web/dist", stage)
        for name in ("LICENSE", "LICENSE-WEIGHTS", "NOTICE"):
            shutil.copy(root / name, stage)
        shutil.copy(root / "hf_space/README.md", stage)
        for tier in ("small", "tiny"):
            base = stage / "models" / tier
            for name, spec in json.loads((base / "model.json").read_bytes())[
                "files"
            ].items():
                if (
                    hashlib.sha256((base / name).read_bytes()).hexdigest()
                    != spec["sha256"]
                ):
                    raise ValueError(name)
        (stage / "SHA256SUMS.txt").write_text(
            "".join(
                hashlib.sha256(p.read_bytes()).hexdigest()
                + "  "
                + p.relative_to(stage).as_posix()
                + "\n"
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            ),
            encoding="utf8",
            newline="\n",
        )
        if dest.exists():
            if dest.is_symlink() or not (dest / "SHA256SUMS.txt").is_file():
                raise FileExistsError(dest)
            dest.rename(Path(tmp) / "previous")
        stage.rename(dest)
    archive = dest.parent / "Neirori-Static-Space.zip"
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(dest).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print("Space", len(z.namelist()), "files", archive.stat().st_size, "bytes")


if __name__ == "__main__":
    pack()
