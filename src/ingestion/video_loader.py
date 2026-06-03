"""
Video loading module.

Uses FFprobe to extract metadata and validates input files.
Supports loading single files or entire directories of footage
(multiple camera angles).
"""

import json
import os
import subprocess
from pathlib import Path

from config.settings import get_settings
from src.core.exceptions import VideoLoadError
from src.core.logger import get_logger
from src.core.schemas import VideoMetadata

logger = get_logger("video_loader")

# Supported video extensions
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v"}


class VideoLoader:
    """
    Loads video files and extracts metadata using FFprobe.

    Supports both single files and directories containing
    multiple camera angles of the same event.
    """

    def __init__(self):
        self.settings = get_settings()
        self.ffprobe_path = self.settings.ffprobe_path

    def load_single(self, file_path: str | Path, camera_id: str = "cam_01") -> VideoMetadata:
        """
        Load a single video file and extract its metadata.

        Args:
            file_path: Path to the video file.
            camera_id: Identifier for this camera angle.

        Returns:
            VideoMetadata with duration, resolution, fps, etc.

        Raises:
            VideoLoadError: If the file doesn't exist or can't be probed.
        """
        path = Path(file_path)

        if not path.exists():
            raise VideoLoadError(f"File not found: {path}", str(path))

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise VideoLoadError(
                f"Unsupported format: {path.suffix}. Supported: {SUPPORTED_EXTENSIONS}",
                str(path),
            )

        logger.info(f"Loading video: {path.name}")

        try:
            probe_data = self._run_ffprobe(str(path))
            metadata = self._parse_probe_data(probe_data, path, camera_id)
            logger.info(
                f"  ✓ {metadata.filename} — {metadata.duration:.1f}s, "
                f"{metadata.width}x{metadata.height}, {metadata.fps:.1f}fps"
            )
            return metadata

        except (subprocess.CalledProcessError, json.JSONDecodeError, KeyError) as e:
            raise VideoLoadError(f"Failed to probe video: {e}", str(path))

    def load_directory(self, dir_path: str | Path) -> list[VideoMetadata]:
        """
        Load all video files from a directory.

        Each file is treated as a separate camera angle,
        automatically assigned sequential camera IDs.

        Args:
            dir_path: Path to directory containing video files.

        Returns:
            List of VideoMetadata, one per file.
        """
        directory = Path(dir_path)

        if not directory.exists():
            raise VideoLoadError(f"Directory not found: {directory}", str(directory))

        if not directory.is_dir():
            raise VideoLoadError(f"Not a directory: {directory}", str(directory))

        # Find all video files
        video_files = sorted([
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ])

        if not video_files:
            raise VideoLoadError(
                f"No video files found in {directory}. "
                f"Supported formats: {SUPPORTED_EXTENSIONS}",
                str(directory),
            )

        logger.info(f"Found {len(video_files)} video file(s) in {directory}")

        metadata_list = []
        for idx, vf in enumerate(video_files):
            camera_id = f"cam_{idx + 1:02d}"
            try:
                meta = self.load_single(vf, camera_id=camera_id)
                metadata_list.append(meta)
            except VideoLoadError as e:
                logger.warning(f"  ⚠ Skipping {vf.name}: {e}")

        if not metadata_list:
            raise VideoLoadError("No valid video files could be loaded", str(directory))

        total_duration = sum(m.duration for m in metadata_list)
        logger.info(
            f"  Total footage: {total_duration:.1f}s "
            f"({total_duration / 60:.1f} min) across {len(metadata_list)} angle(s)"
        )

        return metadata_list

    def _run_ffprobe(self, file_path: str) -> dict:
        """Run ffprobe and return parsed JSON output."""
        cmd = [
            self.ffprobe_path,
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            file_path,
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30,
        )

        if result.returncode != 0:
            raise subprocess.CalledProcessError(
                result.returncode, cmd, result.stdout, result.stderr,
            )

        return json.loads(result.stdout)

    def _parse_probe_data(
        self, data: dict, path: Path, camera_id: str
    ) -> VideoMetadata:
        """Parse ffprobe JSON output into VideoMetadata."""
        # Find the video stream
        video_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                video_stream = stream
                break

        if video_stream is None:
            raise VideoLoadError("No video stream found", str(path))

        # Parse FPS from r_frame_rate (e.g., "30000/1001")
        fps_str = video_stream.get("r_frame_rate", "30/1")
        if "/" in fps_str:
            num, den = fps_str.split("/")
            fps = float(num) / float(den) if float(den) != 0 else 30.0
        else:
            fps = float(fps_str)

        # Duration — try stream first, then format
        duration = float(
            video_stream.get("duration")
            or data.get("format", {}).get("duration", 0)
        )

        # File size
        file_size_bytes = os.path.getsize(path)
        file_size_mb = file_size_bytes / (1024 * 1024)

        return VideoMetadata(
            file_path=path,
            filename=path.name,
            duration=duration,
            fps=fps,
            width=int(video_stream.get("width", 0)),
            height=int(video_stream.get("height", 0)),
            codec=video_stream.get("codec_name", "unknown"),
            file_size_mb=round(file_size_mb, 2),
            camera_id=camera_id,
        )
