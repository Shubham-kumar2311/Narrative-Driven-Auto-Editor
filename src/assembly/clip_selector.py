"""
Clip selector module.

Extracts specific clips from source footage using FFmpeg
with frame-accurate cutting. Handles multi-angle selection
by picking the highest-scored angle for overlapping moments.
"""

import subprocess
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src.core.exceptions import RenderError
from src.core.logger import get_logger, log_progress
from src.core.schemas import EditDecision, EditDecisionList

logger = get_logger("clip_selector")


class ClipSelector:
    """
    Extracts individual clips from source footage.

    Uses FFmpeg for frame-accurate cutting with codec copy
    (no re-encoding) for speed, falling back to re-encode
    when codec copy produces artifacts.
    """

    def __init__(self, work_dir: str | Path = "./temp"):
        self.settings = get_settings()
        self.ffmpeg = self.settings.ffmpeg_path
        self.clips_dir = Path(work_dir) / "clips"
        self.clips_dir.mkdir(parents=True, exist_ok=True)

    def extract_clips(
        self, edl: EditDecisionList
    ) -> list[dict[str, str | Path]]:
        """
        Extract all clips specified in the EDL.

        Args:
            edl: The edit decision list.

        Returns:
            List of dicts with clip_path and decision info.
        """
        logger.info(f"Extracting {len(edl.decisions)} clips from source footage...")

        clips = []

        for i, decision in enumerate(edl.decisions):
            clip_path = self._extract_single(decision, i)

            clips.append({
                "clip_path": clip_path,
                "decision": decision,
                "order": decision.order,
            })

            if (i + 1) % 5 == 0:
                log_progress(i + 1, len(edl.decisions), "clips extracted")

        logger.info(f"  ✓ Extracted {len(clips)} clips")
        return clips

    def _extract_single(
        self, decision: EditDecision, index: int
    ) -> Path:
        """Extract a single clip using FFmpeg."""
        clip_filename = (
            f"clip_{index:03d}_{decision.phase.value}_"
            f"{decision.scene_type.value}.mp4"
        )
        clip_path = self.clips_dir / clip_filename

        if clip_path.exists():
            logger.debug(f"  Clip already exists: {clip_filename}")
            return clip_path

        duration = decision.duration

        # Use re-encoding for precise cuts
        cmd = [
            self.ffmpeg, "-y",
            "-ss", str(decision.start_time),
            "-i", decision.source_file,
            "-t", str(duration),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(clip_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, check=True,
            )
            logger.debug(f"  ✓ Extracted: {clip_filename} ({duration:.1f}s)")
            return clip_path

        except subprocess.CalledProcessError as e:
            raise RenderError(
                f"Failed to extract clip {clip_filename}: {e.stderr[:200]}"
            )

    def select_best_angle(
        self, decisions: list[EditDecision]
    ) -> list[EditDecision]:
        """
        For overlapping time ranges with different camera angles,
        select the highest-scored angle and remove duplicates.
        """
        if not decisions:
            return decisions

        # Group by approximate time window (2-second buckets)
        time_buckets: dict[int, list[EditDecision]] = {}

        for d in decisions:
            bucket_key = int(d.start_time // 2)
            if bucket_key not in time_buckets:
                time_buckets[bucket_key] = []
            time_buckets[bucket_key].append(d)

        # From each bucket, pick the best-scored decision
        best = []
        for bucket_key in sorted(time_buckets.keys()):
            bucket = time_buckets[bucket_key]
            if len(bucket) == 1:
                best.append(bucket[0])
            else:
                # Pick highest score
                winner = max(bucket, key=lambda d: d.score)
                best.append(winner)
                if len(bucket) > 1:
                    logger.debug(
                        f"  Angle selection at t={winner.start_time:.1f}s: "
                        f"chose {winner.camera_id} over "
                        f"{[d.camera_id for d in bucket if d != winner]}"
                    )

        return best
