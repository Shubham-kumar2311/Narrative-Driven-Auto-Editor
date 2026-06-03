"""
Global settings for the Narrative-Driven Auto-Editor.

Settings are loaded from environment variables and .env files,
with sensible defaults for everything. Uses Pydantic Settings
for validation and type coercion.
"""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application-wide configuration."""

    # ── API Keys ───────────────────────────────────────────────────────────
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key (free tier)",
    )

    # ── Whisper (local transcription) ──────────────────────────────────────
    whisper_model_size: str = Field(
        default="base",
        description="Whisper model size: tiny, base, small, medium, large",
    )

    # ── FFmpeg ─────────────────────────────────────────────────────────────
    ffmpeg_path: str = Field(
        default="ffmpeg",
        description="Path to the ffmpeg binary",
    )
    ffprobe_path: str = Field(
        default="ffprobe",
        description="Path to the ffprobe binary",
    )

    # ── Output ─────────────────────────────────────────────────────────────
    output_dir: Path = Field(
        default=Path("./output"),
        description="Directory for rendered output files",
    )
    output_format: str = Field(
        default="mp4",
        description="Output video format",
    )
    output_resolution: str = Field(
        default="1920x1080",
        description="Output video resolution (WxH)",
    )
    target_duration: int = Field(
        default=180,
        description="Target highlight film duration in seconds",
    )
    duration_tolerance: int = Field(
        default=10,
        description="Allowed deviation from target duration in seconds",
    )

    # ── Processing ─────────────────────────────────────────────────────────
    proxy_resolution: str = Field(
        default="640x360",
        description="Resolution for proxy videos used during analysis",
    )
    keyframe_interval: float = Field(
        default=2.0,
        description="Seconds between sampled keyframes for analysis",
    )
    scene_detection_threshold: float = Field(
        default=27.0,
        description="PySceneDetect content detector threshold (lower = more sensitive)",
    )
    min_scene_duration: float = Field(
        default=1.0,
        description="Minimum scene duration in seconds (shorter scenes are merged)",
    )

    # ── Visual Analysis ────────────────────────────────────────────────────
    face_detection_confidence: float = Field(
        default=0.5,
        description="Minimum confidence for face detection (0-1)",
    )
    blur_threshold: float = Field(
        default=100.0,
        description="Laplacian variance threshold below which a frame is 'blurry'",
    )

    # ── Audio Analysis ─────────────────────────────────────────────────────
    vow_keywords: list[str] = Field(
        default=[
            "i do", "take you", "forever", "love", "promise",
            "husband", "wife", "cherish", "honor", "hold",
            "sickness", "health", "richer", "poorer", "death",
            "together", "heart", "soul", "vow", "ring",
        ],
        description="Keywords that indicate wedding vows in transcription",
    )
    speech_energy_threshold: float = Field(
        default=0.02,
        description="RMS energy threshold to distinguish speech from silence",
    )

    # ── Narrative ──────────────────────────────────────────────────────────
    default_narrative_arc: str = Field(
        default="journey_of_love",
        description="Default narrative arc to use",
    )
    narrative_arcs_file: Path = Field(
        default=Path("config/narrative_arcs.yaml"),
        description="Path to the narrative arcs YAML definition file",
    )

    # ── Transitions ────────────────────────────────────────────────────────
    default_transition_duration: float = Field(
        default=1.0,
        description="Default transition duration in seconds",
    )
    crossfade_duration: float = Field(
        default=0.5,
        description="Duration of crossfade transitions",
    )

    # ── Logging ────────────────────────────────────────────────────────────
    log_level: str = Field(
        default="INFO",
        description="Logging level",
    )
    log_file: Optional[str] = Field(
        default=None,
        description="Optional log file path",
    )

    # ── Scoring Weights ────────────────────────────────────────────────────
    weight_visual: float = Field(default=0.25, description="Weight for visual quality score")
    weight_audio: float = Field(default=0.20, description="Weight for audio quality score")
    weight_emotional: float = Field(default=0.30, description="Weight for emotional intensity score")
    weight_narrative: float = Field(default=0.25, description="Weight for narrative relevance score")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

    @property
    def output_width(self) -> int:
        return int(self.output_resolution.split("x")[0])

    @property
    def output_height(self) -> int:
        return int(self.output_resolution.split("x")[1])


# Singleton instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the global settings instance (created on first call)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
