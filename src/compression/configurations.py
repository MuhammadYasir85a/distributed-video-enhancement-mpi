"""Validated encoding settings and the initial A–E comparison matrix."""

from dataclasses import dataclass

from src.core.transcoder import EncodingSettings


@dataclass(frozen=True)
class CompressionConfig(EncodingSettings):
    """A fixed-size H.264 configuration for a reproducible comparison."""

    width: int = 1280
    codec: str = "libx264"
    pixel_format: str = "yuv420p"
    gop: int | None = None
    audio_policy: str = "aac"

    def __post_init__(self) -> None:
        for name in ("width", "height", "crf", "threads"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer.")
        super().__post_init__()
        if self.width < 2 or self.width % 2:
            raise ValueError("Width must be a positive even integer.")
        if self.codec != "libx264":
            raise ValueError("Phase 4A supports only libx264.")
        if self.pixel_format != "yuv420p":
            raise ValueError("Phase 4A supports only yuv420p.")
        if self.gop is not None and (type(self.gop) is not int or self.gop < 1):
            raise ValueError("GOP size must be a positive integer.")
        if self.audio_policy not in ("aac", "drop"):
            raise ValueError("Audio policy must be 'aac' or 'drop'.")


CONFIGURATIONS = {
    "A": CompressionConfig(crf=18),
    "B": CompressionConfig(),
    "C": CompressionConfig(crf=28),
    "D": CompressionConfig(preset="medium"),
    "E": CompressionConfig(preset="slow"),
}
