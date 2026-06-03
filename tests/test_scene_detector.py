"""Tests for scene detection module."""

import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path

from src.core.schemas import Scene, VideoMetadata
from src.analysis.scene_detector import SceneDetector


@pytest.fixture
def sample_metadata():
    """Create sample video metadata for testing."""
    return VideoMetadata(
        file_path=Path("test_video.mp4"),
        filename="test_video.mp4",
        duration=3600.0,  # 1 hour
        fps=30.0,
        width=1920,
        height=1080,
        codec="h264",
        file_size_mb=5000.0,
        camera_id="cam_01",
    )


@pytest.fixture
def detector():
    return SceneDetector()


class TestSceneDetector:
    """Tests for the SceneDetector class."""

    def test_fallback_uniform_split(self, detector, sample_metadata):
        """When PySceneDetect is unavailable, should split uniformly."""
        scenes = detector._fallback_uniform_split(sample_metadata, segment_length=10.0)

        assert len(scenes) > 0
        assert scenes[0].start_time == 0.0
        assert all(s.duration <= 10.0 for s in scenes)
        assert all(s.camera_id == "cam_01" for s in scenes)

        # Total coverage should equal video duration
        total = sum(s.duration for s in scenes)
        assert abs(total - sample_metadata.duration) < 0.01

    def test_fallback_split_short_video(self, detector):
        """Fallback should handle short videos correctly."""
        meta = VideoMetadata(
            file_path=Path("short.mp4"),
            filename="short.mp4",
            duration=5.0,
            fps=30.0,
            width=1280,
            height=720,
        )
        scenes = detector._fallback_uniform_split(meta, segment_length=10.0)
        assert len(scenes) == 1
        assert scenes[0].duration == 5.0

    def test_merge_short_scenes(self, detector):
        """Short scenes should be merged with their predecessor."""
        scenes = [
            Scene(source_file="v.mp4", start_time=0, end_time=5, duration=5),
            Scene(source_file="v.mp4", start_time=5, end_time=5.5, duration=0.5),
            Scene(source_file="v.mp4", start_time=5.5, end_time=12, duration=6.5),
        ]

        merged = detector._merge_short_scenes(scenes)

        # The 0.5s scene should be merged with the first one
        assert len(merged) == 2
        assert merged[0].end_time == 5.5
        assert merged[0].duration == 5.5

    def test_merge_preserves_long_scenes(self, detector):
        """Scenes longer than min_duration should not be merged."""
        scenes = [
            Scene(source_file="v.mp4", start_time=0, end_time=10, duration=10),
            Scene(source_file="v.mp4", start_time=10, end_time=25, duration=15),
        ]

        merged = detector._merge_short_scenes(scenes)
        assert len(merged) == 2

    def test_scene_midpoint(self):
        """Scene midpoint should be correct."""
        scene = Scene(
            source_file="v.mp4",
            start_time=10.0,
            end_time=20.0,
            duration=10.0,
        )
        assert scene.midpoint == 15.0

    def test_detect_scenes_file_not_found(self, detector, sample_metadata):
        """Should raise error for nonexistent file."""
        from src.core.exceptions import SceneDetectionError

        with pytest.raises(SceneDetectionError):
            detector.detect_scenes("nonexistent.mp4", sample_metadata)
