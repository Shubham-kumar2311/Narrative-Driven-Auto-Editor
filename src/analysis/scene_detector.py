"""
Scene detection module.

Wraps PySceneDetect to identify shot boundaries (cuts, fades,
transitions) in video footage. Returns structured Scene objects
with timestamps and representative frame references.
"""

from pathlib import Path
from typing import Optional

import cv2

from config.settings import get_settings
from src.core.exceptions import SceneDetectionError
from src.core.logger import get_logger
from src.core.schemas import Scene, VideoMetadata

logger = get_logger("scene_detector")


class SceneDetector:
    """
    Detects shot boundaries in video footage using PySceneDetect.

    Uses a combination of content-aware and adaptive detection
    to handle both hard cuts and gradual transitions (fades,
    dissolves) common in multi-camera wedding footage.
    """

    def __init__(self):
        self.settings = get_settings()
        self.threshold = self.settings.scene_detection_threshold
        self.min_scene_duration = self.settings.min_scene_duration

    def detect_scenes(
        self,
        video_path: str | Path,
        metadata: VideoMetadata,
        threshold: Optional[float] = None,
    ) -> list[Scene]:
        """
        Detect all scenes (shots) in a video file.

        Args:
            video_path: Path to the video file (or proxy).
            metadata: Video metadata for context.
            threshold: Override detection sensitivity.

        Returns:
            List of Scene objects with timestamps.
        """
        try:
            from scenedetect import ContentDetector, detect
        except ImportError:
            logger.warning(
                "PySceneDetect not installed. Using fallback uniform segmentation."
            )
            return self._fallback_uniform_split(metadata)

        path = Path(video_path)
        if not path.exists():
            raise SceneDetectionError(f"Video file not found: {path}")

        detect_threshold = threshold or self.threshold

        logger.info(
            f"Detecting scenes in {path.name} "
            f"(threshold={detect_threshold}, min_duration={self.min_scene_duration}s)"
        )

        try:
            # Run PySceneDetect
            scene_list = detect(
                str(path),
                ContentDetector(threshold=detect_threshold),
            )

            if not scene_list:
                logger.warning("No scene boundaries found — treating entire video as one scene")
                return [Scene(
                    source_file=str(metadata.file_path),
                    start_time=0.0,
                    end_time=metadata.duration,
                    duration=metadata.duration,
                    camera_id=metadata.camera_id,
                )]

            # Convert to our Scene objects
            scenes = []
            for i, (start, end) in enumerate(scene_list):
                start_sec = start.get_seconds()
                end_sec = end.get_seconds()
                duration = end_sec - start_sec

                # Skip scenes shorter than minimum duration
                if duration < self.min_scene_duration:
                    continue

                scene = Scene(
                    source_file=str(metadata.file_path),
                    start_time=start_sec,
                    end_time=end_sec,
                    duration=duration,
                    start_frame=start.frame_num,
                    end_frame=end.frame_num,
                    camera_id=metadata.camera_id,
                )
                scenes.append(scene)

            # Merge very short adjacent scenes
            scenes = self._merge_short_scenes(scenes)

            logger.info(f"  ✓ Detected {len(scenes)} scenes in {path.name}")
            self._log_scene_summary(scenes)

            return scenes

        except Exception as e:
            raise SceneDetectionError(f"Scene detection failed: {e}")

    def detect_all(
        self,
        preprocessed: dict[str, dict],
    ) -> list[Scene]:
        """
        Run scene detection on all preprocessed videos.

        Args:
            preprocessed: Output from Preprocessor.preprocess_all().

        Returns:
            Combined list of all scenes across all cameras.
        """
        all_scenes = []

        for camera_id, data in preprocessed.items():
            metadata = data["metadata"]
            proxy_path = data.get("proxy_path", metadata.file_path)

            scenes = self.detect_scenes(proxy_path, metadata)

            # Tag scenes with the original file path (not proxy)
            for scene in scenes:
                scene.source_file = str(metadata.file_path)
                scene.camera_id = camera_id

            all_scenes.extend(scenes)

        # Sort by start time
        all_scenes.sort(key=lambda s: s.start_time)

        logger.info(
            f"\nTotal scenes detected across all cameras: {len(all_scenes)}"
        )

        return all_scenes

    def extract_scene_thumbnail(
        self,
        scene: Scene,
        output_dir: str | Path = "./temp/thumbnails",
    ) -> Optional[str]:
        """
        Extract a representative thumbnail frame from the middle of a scene.

        Args:
            scene: The scene to extract a thumbnail for.
            output_dir: Directory to save thumbnails.

        Returns:
            Path to the saved thumbnail, or None if extraction failed.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        thumb_path = out_dir / f"thumb_{scene.scene_id}.jpg"
        if thumb_path.exists():
            return str(thumb_path)

        try:
            cap = cv2.VideoCapture(scene.source_file)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            # Seek to midpoint of scene
            mid_frame = int(scene.midpoint * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)

            ret, frame = cap.read()
            cap.release()

            if ret:
                # Resize to thumbnail size
                thumb = cv2.resize(frame, (320, 180))
                cv2.imwrite(str(thumb_path), thumb)
                scene.thumbnail_path = str(thumb_path)
                return str(thumb_path)

        except Exception as e:
            logger.debug(f"Failed to extract thumbnail for scene {scene.scene_id}: {e}")

        return None

    def _merge_short_scenes(self, scenes: list[Scene]) -> list[Scene]:
        """Merge scenes shorter than min_duration with their neighbors."""
        if len(scenes) <= 1:
            return scenes

        merged = [scenes[0]]

        for scene in scenes[1:]:
            prev = merged[-1]

            # If current scene is too short, merge with previous
            if scene.duration < self.min_scene_duration:
                prev.end_time = scene.end_time
                prev.end_frame = scene.end_frame
                prev.duration = prev.end_time - prev.start_time
            else:
                merged.append(scene)

        return merged

    def _fallback_uniform_split(
        self, metadata: VideoMetadata, segment_length: float = 10.0
    ) -> list[Scene]:
        """
        Fallback: split video into uniform segments when PySceneDetect
        is not available.
        """
        logger.info(
            f"Using fallback: splitting into {segment_length}s segments"
        )
        scenes = []
        t = 0.0
        while t < metadata.duration:
            end = min(t + segment_length, metadata.duration)
            scenes.append(Scene(
                source_file=str(metadata.file_path),
                start_time=t,
                end_time=end,
                duration=end - t,
                camera_id=metadata.camera_id,
            ))
            t = end

        return scenes

    def _log_scene_summary(self, scenes: list[Scene]) -> None:
        """Log a brief summary of detected scenes."""
        if not scenes:
            return

        durations = [s.duration for s in scenes]
        avg_duration = sum(durations) / len(durations)
        min_duration = min(durations)
        max_duration = max(durations)

        logger.info(
            f"  Scene durations — avg: {avg_duration:.1f}s, "
            f"min: {min_duration:.1f}s, max: {max_duration:.1f}s"
        )
