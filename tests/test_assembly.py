"""Tests for assembly engine (clip selector, transitions, renderer)."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.core.schemas import (
    EditDecision,
    EditDecisionList,
    NarrativePhase,
    SceneType,
    TransitionType,
)
from src.assembly.clip_selector import ClipSelector
from src.assembly.transition_engine import TransitionEngine, PHASE_COLOR_GRADES


class TestClipSelector:
    """Tests for the clip selection logic."""

    def test_select_best_angle_single(self):
        """Single angle should be returned as-is."""
        selector = ClipSelector()
        decisions = [
            EditDecision(
                scene_id="s1", source_file="v1.mp4",
                start_time=0, end_time=10, duration=10,
                phase=NarrativePhase.ANTICIPATION,
                scene_type=SceneType.PREPARATION,
                camera_id="cam_01", score=0.8,
            ),
        ]

        result = selector.select_best_angle(decisions)
        assert len(result) == 1

    def test_select_best_angle_picks_highest_score(self):
        """From overlapping angles, should pick highest score."""
        selector = ClipSelector()
        decisions = [
            EditDecision(
                scene_id="s1", source_file="v1.mp4",
                start_time=10, end_time=20, duration=10,
                phase=NarrativePhase.SACRED_MOMENTS,
                scene_type=SceneType.VOWS,
                camera_id="cam_01", score=0.6,
            ),
            EditDecision(
                scene_id="s2", source_file="v2.mp4",
                start_time=10, end_time=20, duration=10,
                phase=NarrativePhase.SACRED_MOMENTS,
                scene_type=SceneType.VOWS,
                camera_id="cam_02", score=0.9,
            ),
        ]

        result = selector.select_best_angle(decisions)
        assert len(result) == 1
        assert result[0].camera_id == "cam_02"
        assert result[0].score == 0.9

    def test_select_best_angle_non_overlapping(self):
        """Non-overlapping clips should all be kept."""
        selector = ClipSelector()
        decisions = [
            EditDecision(
                scene_id="s1", source_file="v1.mp4",
                start_time=0, end_time=10, duration=10,
                phase=NarrativePhase.ANTICIPATION,
                scene_type=SceneType.PREPARATION,
                camera_id="cam_01", score=0.8,
            ),
            EditDecision(
                scene_id="s2", source_file="v1.mp4",
                start_time=50, end_time=60, duration=10,
                phase=NarrativePhase.CELEBRATION,
                scene_type=SceneType.FIRST_DANCE,
                camera_id="cam_01", score=0.7,
            ),
        ]

        result = selector.select_best_angle(decisions)
        assert len(result) == 2


class TestTransitionEngine:
    """Tests for the transition engine."""

    def test_all_phases_have_color_grades(self):
        """Every narrative phase should have a color grade definition."""
        for phase in NarrativePhase:
            assert phase in PHASE_COLOR_GRADES, (
                f"Missing color grade for phase: {phase.value}"
            )

    def test_color_grade_values_valid(self):
        """Color grade values should be within reasonable ranges."""
        for phase, grade in PHASE_COLOR_GRADES.items():
            assert -0.5 <= grade["brightness"] <= 0.5
            assert 0.5 <= grade["contrast"] <= 2.0
            assert 0.5 <= grade["saturation"] <= 2.0
            assert "description" in grade

    def test_transition_descriptions(self):
        """All transition types should have descriptions."""
        engine = TransitionEngine()
        for tt in TransitionType:
            desc = engine.get_transition_description(tt)
            assert desc is not None
            assert len(desc) > 0


class TestEditDecisionList:
    """Tests for the EDL data model."""

    def test_empty_edl(self):
        """Empty EDL should have zero duration."""
        edl = EditDecisionList(
            narrative_arc="test",
            target_duration=180,
        )
        assert edl.total_duration() == 0
        assert len(edl.decisions) == 0

    def test_edl_with_decisions(self):
        """EDL total duration should sum all clips."""
        edl = EditDecisionList(
            narrative_arc="test",
            target_duration=180,
            decisions=[
                EditDecision(
                    scene_id=f"s{i}", source_file="v.mp4",
                    start_time=i * 20, end_time=i * 20 + 15,
                    duration=15,
                    phase=NarrativePhase.CELEBRATION,
                    scene_type=SceneType.RECEPTION,
                    order=i,
                )
                for i in range(10)
            ],
        )

        assert edl.total_duration() == 150  # 10 clips × 15s
        assert len(edl.decisions) == 10
