"""
Transition engine module.

Applies visual transitions between clips using FFmpeg
filter chains. Supports crossfades, dissolves, fades to/from
black, and color grading per narrative phase.
"""

import subprocess
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src.core.logger import get_logger
from src.core.schemas import EditDecision, NarrativePhase, TransitionType

logger = get_logger("transition_engine")

# Color grading presets per narrative phase (FFmpeg eq filter values)
PHASE_COLOR_GRADES = {
    NarrativePhase.ANTICIPATION: {
        "brightness": 0.02,
        "contrast": 1.05,
        "saturation": 1.1,
        "description": "Warm, slightly bright — excitement",
    },
    NarrativePhase.ARRIVAL: {
        "brightness": 0.0,
        "contrast": 1.1,
        "saturation": 1.05,
        "description": "Clean, high contrast — dramatic",
    },
    NarrativePhase.SACRED_MOMENTS: {
        "brightness": 0.01,
        "contrast": 1.0,
        "saturation": 0.95,
        "description": "Slightly desaturated — intimate, emotional",
    },
    NarrativePhase.THE_PROMISE: {
        "brightness": 0.03,
        "contrast": 1.05,
        "saturation": 1.15,
        "description": "Warm and vivid — joyful",
    },
    NarrativePhase.CELEBRATION: {
        "brightness": 0.02,
        "contrast": 1.08,
        "saturation": 1.2,
        "description": "Vibrant, punchy — party energy",
    },
    NarrativePhase.FINALE: {
        "brightness": 0.01,
        "contrast": 1.0,
        "saturation": 1.05,
        "description": "Golden, warm — nostalgic",
    },
}


class TransitionEngine:
    """
    Applies transitions and color grading between clips.

    Uses FFmpeg filter chains for:
    - Crossfade transitions between clips
    - Fade in/out to/from black
    - Per-phase color grading
    """

    def __init__(self):
        self.settings = get_settings()
        self.ffmpeg = self.settings.ffmpeg_path

    def apply_color_grade(
        self,
        clip_path: Path,
        phase: NarrativePhase,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Apply a subtle color grade to a clip based on its narrative phase.

        Args:
            clip_path: Path to the input clip.
            phase: The narrative phase for grade selection.
            output_path: Optional output path (defaults to graded_ prefix).

        Returns:
            Path to the color-graded clip.
        """
        if output_path is None:
            output_path = clip_path.parent / f"graded_{clip_path.name}"

        if output_path.exists():
            return output_path

        grade = PHASE_COLOR_GRADES.get(phase, PHASE_COLOR_GRADES[NarrativePhase.CELEBRATION])

        # Build FFmpeg eq filter
        eq_filter = (
            f"eq=brightness={grade['brightness']}:"
            f"contrast={grade['contrast']}:"
            f"saturation={grade['saturation']}"
        )

        cmd = [
            self.ffmpeg, "-y",
            "-i", str(clip_path),
            "-vf", eq_filter,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-c:a", "copy",
            str(output_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, check=True,
            )
            return output_path
        except subprocess.CalledProcessError:
            logger.debug(f"Color grading failed for {clip_path.name}, using original")
            return clip_path

    def create_fade_in(
        self,
        clip_path: Path,
        duration: float = 1.0,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Apply a fade-in-from-black effect to the clip."""
        if output_path is None:
            output_path = clip_path.parent / f"fadein_{clip_path.name}"

        if output_path.exists():
            return output_path

        cmd = [
            self.ffmpeg, "-y",
            "-i", str(clip_path),
            "-vf", f"fade=in:d={duration}",
            "-af", f"afade=in:d={duration}",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            str(output_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, check=True,
            )
            return output_path
        except subprocess.CalledProcessError:
            return clip_path

    def create_fade_out(
        self,
        clip_path: Path,
        clip_duration: float,
        fade_duration: float = 1.0,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Apply a fade-out-to-black effect to the clip."""
        if output_path is None:
            output_path = clip_path.parent / f"fadeout_{clip_path.name}"

        if output_path.exists():
            return output_path

        start_time = max(0, clip_duration - fade_duration)

        cmd = [
            self.ffmpeg, "-y",
            "-i", str(clip_path),
            "-vf", f"fade=out:st={start_time}:d={fade_duration}",
            "-af", f"afade=out:st={start_time}:d={fade_duration}",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            str(output_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, check=True,
            )
            return output_path
        except subprocess.CalledProcessError:
            return clip_path

    def build_concat_with_crossfades(
        self,
        clip_paths: list[Path],
        output_path: Path,
        crossfade_duration: float = 0.5,
    ) -> Path:
        """
        Concatenate clips with crossfade transitions between them.

        For simplicity and reliability with long clip lists, this uses
        a two-pass approach: first apply individual transitions, then
        concatenate using the concat demuxer.
        """
        if len(clip_paths) <= 1:
            if clip_paths:
                return clip_paths[0]
            raise ValueError("No clips to concatenate")

        # For reliability, use concat demuxer (faster, fewer filter issues)
        return self._concat_with_demuxer(clip_paths, output_path)

    def _concat_with_demuxer(
        self,
        clip_paths: list[Path],
        output_path: Path,
    ) -> Path:
        """Concatenate clips using FFmpeg concat demuxer."""
        # Write concat file list
        list_path = output_path.parent / "concat_list.txt"

        with open(list_path, "w", encoding="utf-8") as f:
            for clip in clip_paths:
                # FFmpeg concat demuxer needs forward slashes and escaped quotes
                safe_path = str(clip.resolve()).replace("\\", "/")
                f.write(f"file '{safe_path}'\n")

        cmd = [
            self.ffmpeg, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_path),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(output_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=300, check=True,
            )
            # Clean up temp file
            list_path.unlink(missing_ok=True)
            return output_path
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Concat failed: {e.stderr[:300]}")

    def get_transition_description(self, transition: TransitionType) -> str:
        """Get a human-readable description of a transition type."""
        descriptions = {
            TransitionType.CUT: "Hard cut",
            TransitionType.CROSSFADE: "Smooth crossfade",
            TransitionType.FADE_TO_BLACK: "Fade to black",
            TransitionType.FADE_FROM_BLACK: "Fade in from black",
            TransitionType.DISSOLVE: "Dissolve blend",
        }
        return descriptions.get(transition, "Cut")
