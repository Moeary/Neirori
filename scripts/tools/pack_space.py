"""Build an uploadable static Space in hf_space/. Never contacts or writes to the Hub."""

import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
LFS_RULES = "".join(
    f"*.{suffix} filter=lfs diff=lfs merge=lfs -text\n"
    for suffix in ("onnx", "bin", "wasm", "wav")
)


def pack():
    if not (root / "web/index.html").is_file():
        subprocess.run(["pixi", "run", "build-web"], cwd=root, check=True)
    site = root / "web"
    if site.resolve() != site or any(
        item.is_symlink() or not item.resolve().is_relative_to(site)
        for item in site.rglob("*")
    ):
        raise ValueError("Static site must be self-contained")
    out = root / "hf_space"
    dest = out / "space"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / "space"
        shutil.copytree(site, stage)
        for name in ("LICENSE", "LICENSE-WEIGHTS", "NOTICE"):
            shutil.copy(root / name, stage)
        shutil.copy(Path(__file__).with_name("space_readme.md"), stage / "README.md")
        (stage / ".gitattributes").write_text(LFS_RULES, encoding="utf8", newline="\n")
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
    archive = out / "Neirori-Static-Space.zip"
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(dest).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or "README.md" not in z.namelist():
            raise ValueError("Invalid Space archive")
    print("Space", len(z.namelist()), "files", archive.stat().st_size, "bytes")


if __name__ == "__main__":
    pack()
