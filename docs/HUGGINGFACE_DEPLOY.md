# Publish a static studio

1. Place the combined browser release in `hf_release/browser/` or unpack the Small, Tiny and vocoder releases under their original directory names in `hf_release/`. Weights are separate from the source tree.
2. Run `pixi run build-web`. Vite compiles [Studio](../neirori/studio/) into the disposable root `web/` folder. The build validates both graph manifests and stages the shared vocoder, lexicon and Mel filters. Run `pixi run -e web test-web` with Chrome installed. Use `pixi run serve` for the loopback preview on port 4174.
3. Run `pixi run pack-hf`. The [packager](../scripts/tools/pack_space.py) copies the site and the [Space template](../scripts/tools/space_readme.md) into `hf_release/space/` and produces `hf_release/Neirori-Static-Space.zip`. The archive root includes index.html, README.md with [Static Space metadata](https://huggingface.co/docs/hub/spaces-config-reference), local WASM, voice presets, model assets, license notices and checksums.
4. Create a **Static** Space and upload the contents of that directory at the repository root. No build command, Python server, token or external inference API is required. Packaging performs no upload. Use large-file storage where required by your host.

### Paths and isolation

Vite emits relative paths. The installed version serves local models by default. To host the graphs separately set `root` in `models.config.json` to the public HTTPS folder containing `small/`, `tiny/` and `vocos_tiny.onnx`. Alternatively append `?models=https%3A%2F%2Fhuggingface.co%2FORG%2FREPO%2Fresolve%2Fmain%2Fmodels%2F`. Only use trusted origins. The remote server must permit CORS including redirected downloads. No uploaded reference or script is transmitted. The dictionary, filter bank, presets, runtime and worklet stay with the page.

Serve WASM as `application/wasm`, JS modules and workers as JavaScript, and model binaries unchanged. Do not rewrite missing assets to index.html. HTTPS or loopback is required for the microphone and WebGPU. For multithreaded WASM use the following response headers on the entire site.

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

For Nginx use `add_header` with these names and values and `always`. On Cloudflare Pages place the headers under a `/*` rule in `_headers`. On Vercel add them to a headers rule matching `/(.*)`. Where the host cannot set headers, a same-origin service worker requests isolation on a single reload. Parent frames can prevent isolation or microphone access. Open the Space directly or use WASM ×1. Adding `?single` skips automatic worker registration on unisolated hosts. The backend display reports the actual selected runtime. WebGPU can still run some operations on the CPU.

### Privacy and maintenance

IndexedDB persists only references the user saves. Removing a voice deletes the record and evicts its active cache entry. A model or backend switch rebuilds the inference worker. Use a dedicated origin. Keep the bundled notices with the app. Replace the model JSON, graphs and blob atomically. Regenerate SHA256SUMS after changes.

### Package all model releases

A maintainer with the four original local model folders can run `pixi run build-web`, `pixi run pack-hf`, then `pixi run python scripts/tools/release.py`. The final command checks tensor counts, compares graphs and compressed assets, adds the cards, and hashes every release file. Rerun it after changes to the distributed files. The Space folder and ZIP are standalone. The model folders are intended for separate Hub repositories.
