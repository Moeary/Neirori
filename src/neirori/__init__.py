"""Neirori. Speech synthesis with local reference audio."""

__version__ = "1.0.0"


def __getattr__(name):
    if name == "Synthesizer":
        from .infer.synthesis import Synthesizer

        return Synthesizer
    raise AttributeError(name)
