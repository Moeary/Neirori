"""Exercise the same loopback server used by the CLI and browser regression suite."""

from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from neirori.serve import make_server


@pytest.mark.parametrize("isolated", [True, False])
def test_static_preview(tmp_path, isolated):
    web = tmp_path / "web"
    web.mkdir()
    with pytest.raises(FileNotFoundError, match="build-web"):
        make_server(web)
    (tmp_path / "outside.txt").write_bytes(b"outside")
    (web / "index.html").write_bytes(b"Studio")
    (web / "assets").mkdir()
    with make_server(web, isolated=isolated) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        root = f"http://127.0.0.1:{server.server_port}/"
        try:
            with urlopen(root, timeout=5) as response:
                assert response.read() == b"Studio"
                for header, value in [
                    ("Cross-Origin-Opener-Policy", "same-origin"),
                    ("Cross-Origin-Embedder-Policy", "require-corp"),
                ]:
                    assert response.headers.get(header) == (value if isolated else None)
            for name, mime in [
                ("icon.png", "image/png"),
                ("assets/runtime.wasm", "application/wasm"),
                ("worklet.js", "text/javascript"),
                ("weights.bin", "application/octet-stream"),
            ]:
                (web / name).write_bytes(b"test")
                with urlopen(
                    Request(root + name + "?v=1", method="HEAD"), timeout=5
                ) as response:
                    assert response.headers.get_content_type() == mime
                    assert response.headers["Content-Length"] == "4"
                    assert response.read() == b""
            for missing in ("assets/", "missing", "%2e%2e/outside.txt"):
                with pytest.raises(HTTPError) as error:
                    urlopen(root + missing, timeout=5)
                assert error.value.code == 404
        finally:
            server.shutdown()
            thread.join()
