"""Local preview of a built Neirori Studio, using only the standard library."""

from argparse import ArgumentParser
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

DEFAULT_ROOT = Path("web")


class StudioHandler(SimpleHTTPRequestHandler):
    extensions_map: ClassVar[dict[str, str]] = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8",
        ".json": "application/json",
        ".wasm": "application/wasm",
        ".png": "image/png",
        ".svg": "image/svg+xml",
        ".wav": "audio/wav",
        ".txt": "text/plain; charset=utf-8",
        ".bin": "application/octet-stream",
        ".f32": "application/octet-stream",
        ".onnx": "application/octet-stream",
    }

    def __init__(self, *args, isolated, **kwargs):
        self.isolated = isolated
        super().__init__(*args, **kwargs)

    def end_headers(self):
        if self.isolated:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self):
        root = Path(self.directory)
        path = Path(self.translate_path(self.path))
        if path == root:
            self.path = "/index.html"
            path = root / "index.html"
        try:
            allowed = path.resolve().is_relative_to(root) and path.is_file()
        except (OSError, RuntimeError, ValueError):
            allowed = False
        if not allowed:
            self.send_error(HTTPStatus.NOT_FOUND)
            return None
        return super().send_head()

    def log_message(self, *args):
        # URLs can include user-supplied model locations. Do not log them.
        pass


def make_server(directory=DEFAULT_ROOT, *, port=0, isolated=True):
    root = Path(directory).resolve()
    if not (root / "index.html").is_file():
        raise FileNotFoundError(
            f"No index.html in {root}. Run 'pixi run build-web' first."
        )
    handler = partial(StudioHandler, directory=str(root), isolated=isolated)
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv=None):
    parser = ArgumentParser(description="Preview the compiled Neirori Studio locally")
    parser.add_argument("--port", type=int, default=4174)
    parser.add_argument("--directory", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Port must be in the range 0–65535.")
    try:
        server = make_server(args.directory, port=args.port)
    except OSError as exc:
        parser.error(str(exc))
    with server:
        print(f"Neirori Studio at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
