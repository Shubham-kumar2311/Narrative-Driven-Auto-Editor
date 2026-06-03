"""Tests for audio analysis module."""

import pytest
from unittest.mock import patch, MagicMock

from src.core.schemas import AudioAnalysis, AudioSegment, Scene
from src.analysis.audio_analyzer import AudioAnalyzer


@pytest.fixture
def analyzer():
    return AudioAnalyzer()


@pytest.fixture
def sample_scenes():
    return [
        Scene(source_file="v.mp4", start_time=0, end_time=10, duration=10),
        Scene(source_file="v.mp4", start_time=10, end_time=25, duration=15),
        Scene(source_file="v.mp4", start_time=25, end_time=40, duration=15),
    ]


class TestAudioAnalyzer:
    """Tests for the AudioAnalyzer class."""

    def test_empty_analysis(self, analyzer):
        """Empty analysis should have sensible defaults."""
        analysis = analyzer._empty_analysis("test_id")

        assert analysis.scene_id == "test_id"
        assert analysis.has_speech is False
        assert analysis.has_music is False
        assert analysis.transcript == ""
        assert analysis.vow_keywords_found == []

    def test_vow_keyword_detection(self):
        """Should detect common wedding vow keywords."""
        from config.settings import get_settings
        settings = get_settings()

        test_text = "I take you to be my wife, to have and to hold, forever and ever"
        text_lower = test_text.lower()

        keywords_found = [
            kw for kw in settings.vow_keywords
            if kw in text_lower
        ]

        assert "take you" in keywords_found
        assert "wife" in keywords_found
        assert "forever" in keywords_found

    def test_audio_segment_model(self):
        """AudioSegment should validate correctly."""
        segment = AudioSegment(
            start_time=10.0,
            end_time=15.0,
            duration=5.0,
            segment_type="speech",
            transcript="I do",
            confidence=0.95,
            keywords_found=["i do"],
        )

        assert segment.segment_type == "speech"
        assert segment.transcript == "I do"
        assert "i do" in segment.keywords_found

    def test_audio_analysis_model(self):
        """AudioAnalysis model should handle all fields."""
        analysis = AudioAnalysis(
            scene_id="scene_001",
            has_speech=True,
            has_music=False,
            speech_ratio=0.7,
            avg_energy=0.05,
            peak_energy=0.15,
            transcript="Do you take this person",
            vow_keywords_found=["take"],
        )

        assert analysis.has_speech is True
        assert analysis.speech_ratio == 0.7
        assert len(analysis.vow_keywords_found) == 1
