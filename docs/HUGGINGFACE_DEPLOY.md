# Publish Weights and Static Studio to Hugging Face

Neirori separates the **model weights repository** (`Moear/Neirori-V1`, staged locally in `hf_release/`) from the **Static Space** (`Moear/Neirori`, staged locally in `hf_space/`). Packaging commands never contact or write to the Hub automatically.

## 1. Stage the Static Space locally

1. Download or assemble the model snapshot in `hf_release/` following the [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) layout (`small/onnx/`, `tiny/onnx/`, `vocos-tiny/neirori-v1-vocos-tiny.onnx`, `frontend/`).
2. Run `pixi run build-web`. Vite compiles [Studio](../neirori/studio/) into the gitignored `web/` folder, validates both `model.json` manifests, and stages the shared vocoder, lexicon and Mel filter bank. Run `pixi run -e web test-web` (requires Chrome) or `pixi run serve` for loopback preview on `http://127.0.0.1:4174/`.
3. Run `pixi run pack-hf`. [pack_space.py](../scripts/tools/pack_space.py) copies `web/`, [space_readme.md](../scripts/tools/space_readme.md), licenses, `.gitattributes` (LFS rules for `*.onnx`, `*.bin`, `*.wasm`, `*.wav`) and `SHA256SUMS.txt` into `hf_space/space/` and archives `hf_space/Neirori-Static-Space.zip`.
4. Run `pixi run release` to validate `hf_release/` safetensors parameter counts, ONNX hashes, unified Model Card, root `SHA256SUMS.txt` and `hf_space/` archive integrity.

## 2. Manual upload commands

When ready to publish from an authenticated `hf` CLI session:

```sh
# 1) Model weights repository (Moear/Neirori-V1)
hf repos create Moear/Neirori-V1 --type model --public --exist-ok
hf upload Moear/Neirori-V1 hf_release . --repo-type model

# 2) Static Browser Studio Space (Moear/Neirori)
hf repos create Moear/Neirori --type space --sdk static --public --exist-ok
hf upload Moear/Neirori hf_space/space . --repo-type space
```

No Space GPU/CPU hardware, Python server or external inference API is required. `hf upload` handles large binaries (`ort-wasm` ~24.3 MB, `weights.bin` ~22.7 MB / 11.5 MB, `safetensors`) via Hugging Face Xet / LFS automatically.

## 3. Paths and cross-origin isolation

Vite emits relative paths and serves local models by default. To load models from a separate HTTPS host (for example, directly from `Moear/Neirori-V1`), set `root` in `models.config.json` or append `?models=<encoded-url>` pointing to a CORS-enabled folder containing `small/`, `tiny/` and `vocos_tiny.onnx`. Only use trusted origins.

Serve `.wasm` as `application/wasm`, JS modules/workers as `text/javascript`, and model binaries unchanged. HTTPS or loopback is required for microphone recording and WebGPU. For multithreaded WASM (`WASM ×4`), return these headers across the site:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

- **Nginx**: `add_header ... always;`
- **Cloudflare Pages**: place both headers under `/*` in `_headers`.
- **Vercel**: attach both headers under `/(.*)`.
- **Hugging Face Static Spaces / static hosts without custom headers**: bundled `coi-serviceworker.js` requests cross-origin isolation on reload when opened directly in its own tab (e.g., `https://moear-neirori.static.hf.space/`). Inside an embedded Space iframe, browsers may restrict isolation or microphone access; the UI falls back cleanly to `WASM ×1` or `WebGPU`. Append `?single` to skip service-worker registration.

## 4. Privacy and maintenance

IndexedDB stores only voices the user explicitly saves. Deleting a voice evicts its IndexedDB entry and active cache. Switching model tier or backend resets the Worker. Replace `model.json`, ONNX graphs and `weights.bin` atomically and rerun `pixi run release` to refresh `SHA256SUMS.txt`.
