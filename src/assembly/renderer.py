"""
Final renderer module.

Takes the extracted clips with transitions and concatenates
them into the final highlight film. Handles final encoding,
resolution scaling, and output format.
"""

import subprocess
import time
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src.core.exceptions import RenderError
from src.core.logger import get_logger
from src.core.schemas import (
    EditDecisionList,
    HighlightFilm,
    TransitionType,
)
from src.assembly.clip_selector import ClipSelector
from src.assembly.transition_engine import TransitionEngine

logger = get_logger("renderer")


class Renderer:
    """
    Renders the final highlight film from extracted clips.

    Pipeline:
    1. Extract individual clips from source footage
    2. Apply color grading per narrative phase
    3. Apply fade-in to first clip, fade-out to last
    4. Concatenate all clips with transitions
    5. Scale to output resolution
    6. Encode final output
    """

    def __init__(self, work_dir: str | Path = "./temp"):
        self.settings = get_settings()
        self.ffmpeg = self.settings.ffmpeg_path
        self.work_dir = Path(work_dir)
        self.clip_selector = ClipSelector(work_dir)
        self.transition_engine = TransitionEngine()

    def render(
        self,
        edl: EditDecisionList,
        output_path: Optional[str | Path] = None,
    ) -> HighlightFilm:
        """
        Render the final highlight film from an EDL.

        Args:
            edl: The edit decision list specifying all clips.
            output_path: Where to save the final video.

        Returns:
            HighlightFilm metadata about the rendered output.
        """
        start_time = time.time()

        if output_path is None:
            output_dir = Path(self.settings.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"highlight_{edl.narrative_arc}.{self.settings.output_format}"
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Rendering highlight film: {len(edl.decisions)} clips → {output_path.name}"
        )

        # Step 1: Extract clips
        logger.info("  Step 1/4: Extracting clips...")
        clips = self.clip_selector.extract_clips(edl)

        if not clips:
            raise RenderError("No clips were extracted from the EDL")

        # Step 2: Apply color grading
        logger.info("  Step 2/4: Applying color grading...")
        graded_paths = []
        for clip_data in clips:
            clip_path = Path(clip_data["clip_path"])
            decision = clip_data["decision"]

            graded = self.transition_engine.apply_color_grade(
                clip_path, decision.phase,
            )
            graded_paths.append(graded)

        # Step 3: Apply fade-in/fade-out to first/last clips
        logger.info("  Step 3/4: Applying transitions...")
        if graded_paths:
            # Fade in on first clip
            first_decision = clips[0]["decision"]
            if first_decision.transition_in == TransitionType.FADE_FROM_BLACK:
                graded_paths[0] = self.transition_engine.create_fade_in(
                    graded_paths[0], duration=1.5,
                )

            # Fade out on last clip
            last_decision = clips[-1]["decision"]
            if last_decision.transition_out == TransitionType.FADE_TO_BLACK:
                graded_paths[-1] = self.transition_engine.create_fade_out(
                    graded_paths[-1],
                    clip_duration=last_decision.duration,
                    fade_duration=2.0,
                )

        # Step 4: Concatenate all clips
        logger.info("  Step 4/4: Concatenating and encoding final output...")
        temp_concat = self.work_dir / "temp_concat.mp4"

        try:
            self.transition_engine.build_concat_with_crossfades(
                graded_paths, temp_concat,
            )
        except Exception as e:
            raise RenderError(f"Concatenation failed: {e}")

        # Final encode with target resolution
        self._final_encode(temp_concat, output_path)

        # Calculate render time
        render_time = time.time() - start_time

        # Get output duration
        duration = self._probe_duration(output_path)

        result = HighlightFilm(
            output_path=output_path,
            duration=duration,
            resolution=self.settings.output_resolution,
            format=self.settings.output_format,
            narrative_arc=edl.narrative_arc,
            num_clips=len(clips),
            scenes_analyzed=len(edl.decisions),
            render_time=render_time,
        )

        logger.info(
            f"\n  ✓ Highlight film rendered successfully!"
            f"\n    Output: {output_path}"
            f"\n    Duration: {duration:.1f}s"
            f"\n    Clips: {len(clips)}"
            f"\n    Render time: {render_time:.1f}s"
        )

        return result

    def _final_encode(self, input_path: Path, output_path: Path) -> None:
        """Final encoding pass with target resolution and quality."""
        width = self.settings.output_width
        height = self.settings.output_height

        # Scale filter that handles odd dimensions
        scale_filter = (
            f"scale={width}:{height}:"
            f"force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )

        cmd = [
            self.ffmpeg, "-y",
            "-i", str(input_path),
            "-vf", scale_filter,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-profile:v", "high",
            "-level", "4.1",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "48000",
            "-movflags", "+faststart",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=600, check=True,
            )
        except subprocess.CalledProcessError as e:
            # Fall back to simpler encode
            logger.warning("Complex encode failed, trying simple encode...")
            cmd_simple = [
                self.ffmpeg, "-y",
                "-i", str(input_path),
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "20",
                "-c:a", "aac",
                str(output_path),
            ]
            try:
                subprocess.run(
                    cmd_simple, capture_output=True, text=True,
                    timeout=600, check=True,
                )
            except subprocess.CalledProcessError as e2:
                raise RenderError(f"Final encode failed: {e2.stderr[:200]}")

    def _probe_duration(self, video_path: Path) -> float:
        """Get the duration of a video file using ffprobe."""
        try:
            cmd = [
                self.settings.ffprobe_path,
                "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(video_path),
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=10,
            )
            return float(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError):
            return 0.0

    def render_preview(
        self,
        edl: EditDecisionList,
        output_path: Optional[str | Path] = None,
    ) -> Path:
        """
        Render a quick low-resolution preview of the highlight film.
        Useful for validation before the final high-quality render.
        """
        if output_path is None:
            output_path = self.work_dir / "preview.mp4"

        # Temporarily lower quality settings
        original_resolution = self.settings.output_resolution
        self.settings.output_resolution = "640x360"

        try:
            result = self.render(edl, output_path)
            return result.output_path
        finally:
            self.settings.output_resolution = original_resolution
