from dataclasses import dataclass
from typing import Literal


EncoderType = Literal["soundstream", "dummy"]


@dataclass(frozen=True)
class ModelConfig:
    content_encoder: EncoderType = "soundstream"
    """Content encoder architecture; dummy is a placeholder network."""

    speech_encoder: EncoderType = "soundstream"
    """Target-speaker encoder architecture; dummy is a placeholder network."""
