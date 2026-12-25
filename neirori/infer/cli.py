import sys
from argparse import ArgumentParser
from pathlib import Path


def main():
    if sys.argv[1:2] == ["serve"] and "--reference" not in sys.argv:
        from neirori.serve import main as serve

        return serve(sys.argv[2:])
    p = ArgumentParser(
        description="Local bilingual speech synthesis",
        epilog="Use neirori-cli serve --help to preview the built Studio.",
    )
    script = p.add_mutually_exclusive_group(required=True)
    script.add_argument("text", nargs="?")
    script.add_argument(
        "--input", type=Path, help="Read a UTF-8 script without shell quoting"
    )
    p.add_argument("--reference", required=True)
    p.add_argument("--out", default="speech.wav")
    p.add_argument("--tier", choices=["base", "small", "tiny"], default="small")
    p.add_argument("--backend", choices=["torch", "onnx"], default="onnx")
    p.add_argument("--root", default="hf_release")
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int)
    p.add_argument("--tau", type=float)
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args()
    text = a.input.read_text(encoding="utf-8-sig") if a.input else a.text
    if not text or not text.strip():
        p.error("empty text")
    import soundfile as sf

    from .synthesis import Synthesizer

    s = Synthesizer(a.root, a.tier, a.backend, a.device).set_voice(a.reference)
    sf.write(a.out, s.speak(text, a.steps, a.tau, a.speed), 24000)


if __name__ == "__main__":
    main()
