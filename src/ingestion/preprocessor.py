"""
Video preprocessing module.

Generates low-resolution proxy videos for fast analysis,
extracts audio tracks, and samples keyframes at regular intervals.
All heavy lifting is done through FFmpeg subprocess calls.
"""

import subprocess
from pathlib import Path

from config.settings import get_settings
from src.core.exceptions import PreprocessingError
from src.core.logger import get_logger, log_progress
from src.core.schemas import VideoMetadata

logger = get_logger("preprocessor")


class Preprocessor:
    """
    Prepares raw footage for the analysis pipeline.

    Creates proxy videos (lower resolution for faster processing),
    extracts audio tracks, and samples keyframes at configurable
    intervals for visual analysis.
    """

    def __init__(self, work_dir: str | Path = "./temp"):
        self.settings = get_settings()
        self.ffmpeg = self.settings.ffmpeg_path
        self.work_dir = Path(work_dir)
        self.proxy_dir = self.work_dir / "proxy"
        self.audio_dir = self.work_dir / "audio"
        self.frames_dir = self.work_dir / "frames"

        # Create working directories
        for d in [self.proxy_dir, self.audio_dir, self.frames_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def generate_proxy(self, metadata: VideoMetadata) -> Path:
        """
        Generate a low-resolution proxy video for faster analysis.

        Args:
            metadata: Source video metadata.

        Returns:
            Path to the generated proxy video.
        """
        proxy_path = self.proxy_dir / f"proxy_{metadata.filename}"

        if proxy_path.exists():
            logger.info(f"  Proxy already exists: {proxy_path.name}")
            return proxy_path

        logger.info(f"  Generating proxy for {metadata.filename}...")

        resolution = self.settings.proxy_resolution
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(metadata.file_path),
            "-vf", f"scale={resolution.replace('x', ':')}",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "28",
            "-c:a", "aac",
            "-b:a", "64k",
            "-movflags", "+faststart",
            str(proxy_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=600, check=True,
            )
            logger.info(f"  ✓ Proxy created: {proxy_path.name}")
            return proxy_path
        except subprocess.CalledProcessError as e:
            raise PreprocessingError(f"Proxy generation failed: {e.stderr[:200]}")
        except subprocess.TimeoutExpired:
            raise PreprocessingError("Proxy generation timed out (10 min limit)")

    def extract_audio(self, metadata: VideoMetadata) -> Path:
        """
        Extract the audio track as a WAV file for analysis.

        Args:
            metadata: Source video metadata.

        Returns:
            Path to the extracted audio WAV file.
        """
        audio_path = self.audio_dir / f"{metadata.file_path.stem}.wav"

        if audio_path.exists():
            logger.info(f"  Audio already extracted: {audio_path.name}")
            return audio_path

        logger.info(f"  Extracting audio from {metadata.filename}...")

        cmd = [
            self.ffmpeg, "-y",
            "-i", str(metadata.file_path),
            "-vn",  # no video
            "-acodec", "pcm_s16le",
            "-ar", "16000",  # 16kHz for Whisper
            "-ac", "1",  # mono
            str(audio_path),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=300, check=True,
            )
            logger.info(f"  ✓ Audio extracted: {audio_path.name}")
            return audio_path
        except subprocess.CalledProcessError as e:
            raise PreprocessingError(f"Audio extraction failed: {e.stderr[:200]}")

    def extract_keyframes(
        self, metadata: VideoMetadata, interval: float | None = None
    ) -> list[Path]:
        """
        Sample keyframes from the video at regular intervals.

        Args:
            metadata: Source video metadata.
            interval: Seconds between keyframes (default from settings).

        Returns:
            List of paths to extracted frame images.
        """
        if interval is None:
            interval = self.settings.keyframe_interval

        frames_subdir = self.frames_dir / metadata.file_path.stem
        frames_subdir.mkdir(parents=True, exist_ok=True)

        # Check if frames already exist
        existing = sorted(frames_subdir.glob("frame_*.jpg"))
        if existing:
            logger.info(f"  Keyframes already extracted: {len(existing)} frames")
            return existing

        logger.info(
            f"  Extracting keyframes every {interval}s from {metadata.filename}..."
        )

        cmd = [
            self.ffmpeg, "-y",
            "-i", str(metadata.file_path),
            "-vf", f"fps=1/{interval}",
            "-q:v", "3",  # JPEG quality (2-5 range, lower=better)
            str(frames_subdir / "frame_%06d.jpg"),
        ]

        try:
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=600, check=True,
            )
            frames = sorted(frames_subdir.glob("frame_*.jpg"))
            logger.info(f"  ✓ Extracted {len(frames)} keyframes")
            return frames
        except subprocess.CalledProcessError as e:
            raise PreprocessingError(f"Keyframe extraction failed: {e.stderr[:200]}")

    def preprocess_all(
        self, metadata_list: list[VideoMetadata]
    ) -> dict[str, dict]:
        """
        Run full preprocessing on all input videos.

        Returns a dict mapping camera_id to preprocessing results:
        {
            "cam_01": {
                "metadata": VideoMetadata,
                "proxy_path": Path,
                "audio_path": Path,
                "keyframes": [Path, ...],
            }
        }
        """
        results = {}

        for i, meta in enumerate(metadata_list):
            logger.info(
                f"\nPreprocessing [{i + 1}/{len(metadata_list)}]: {meta.filename}"
            )

            proxy = self.generate_proxy(meta)
            audio = self.extract_audio(meta)
            frames = self.extract_keyframes(meta)

            results[meta.camera_id] = {
                "metadata": meta,
                "proxy_path": proxy,
                "audio_path": audio,
                "keyframes": frames,
            }

            log_progress(i + 1, len(metadata_list), "videos preprocessed")

        return results
