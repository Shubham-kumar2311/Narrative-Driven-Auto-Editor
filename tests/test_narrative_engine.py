"""Tests for narrative engine (arc loading, moment ranking, EDL generation)."""

import pytest
from pathlib import Path

from src.core.schemas import (
    EditDecision,
    EditDecisionList,
    MomentScore,
    NarrativeArc,
    NarrativePhase,
    PhaseDefinition,
    Scene,
    SceneClassification,
    SceneType,
    AudioAnalysis,
    VisualAnalysis,
)
from src.narrative.arc_engine import NarrativeArcEngine
from src.narrative.moment_ranker import MomentRanker
from src.narrative.edit_decision import EditDecisionGenerator


@pytest.fixture
def arc_engine():
    return NarrativeArcEngine()


@pytest.fixture
def moment_ranker():
    return MomentRanker()


@pytest.fixture
def edl_generator():
    return EditDecisionGenerator()


@pytest.fixture
def sample_arc():
    """Create a simple test narrative arc."""
    return NarrativeArc(
        arc_id="test_arc",
        name="Test Arc",
        description="A test narrative arc",
        total_duration=60,
        phases=[
            PhaseDefinition(
                phase=NarrativePhase.ANTICIPATION,
                name="Start",
                target_duration=15,
                preferred_scene_types=[SceneType.PREPARATION],
            ),
            PhaseDefinition(
                phase=NarrativePhase.SACRED_MOMENTS,
                name="Middle",
                target_duration=30,
                preferred_scene_types=[SceneType.VOWS, SceneType.CEREMONY],
            ),
            PhaseDefinition(
                phase=NarrativePhase.FINALE,
                name="End",
                target_duration=15,
                preferred_scene_types=[SceneType.CANDID],
            ),
        ],
    )


class TestNarrativeArcEngine:
    """Tests for narrative arc loading and scene-to-phase mapping."""

    def test_default_arc_exists(self, arc_engine):
        """Should always have the default journey_of_love arc."""
        arc = arc_engine.get_arc("journey_of_love")
        assert arc is not None
        assert arc.name == "The Journey of Love"
        assert len(arc.phases) == 6

    def test_list_arcs(self, arc_engine):
        """Should list available arcs."""
        arcs = arc_engine.list_arcs()
        assert len(arcs) > 0
        assert any(a["id"] == "journey_of_love" for a in arcs)

    def test_invalid_arc_raises_error(self, arc_engine):
        """Should raise NarrativeError for unknown arc."""
        from src.core.exceptions import NarrativeError
        with pytest.raises(NarrativeError):
            arc_engine.get_arc("nonexistent_arc")

    def test_map_vows_to_sacred_moments(self, arc_engine):
        """Vows should map to the sacred_moments phase."""
        arc = arc_engine.get_arc("journey_of_love")
        classification = SceneClassification(
            scene_id="test",
            primary_type=SceneType.VOWS,
            confidence=0.9,
        )

        phase = arc_engine.map_scene_to_phase(classification, arc)
        assert phase == NarrativePhase.SACRED_MOMENTS

    def test_map_first_dance_to_celebration(self, arc_engine):
        """First dance should map to celebration phase."""
        arc = arc_engine.get_arc("journey_of_love")
        classification = SceneClassification(
            scene_id="test",
            primary_type=SceneType.FIRST_DANCE,
            confidence=0.8,
        )

        phase = arc_engine.map_scene_to_phase(classification, arc)
        assert phase == NarrativePhase.CELEBRATION

    def test_map_preparation_to_anticipation(self, arc_engine):
        """Preparation should map to anticipation phase."""
        arc = arc_engine.get_arc("journey_of_love")
        classification = SceneClassification(
            scene_id="test",
            primary_type=SceneType.PREPARATION,
            confidence=0.85,
        )

        phase = arc_engine.map_scene_to_phase(classification, arc)
        assert phase == NarrativePhase.ANTICIPATION


class TestMomentRanker:
    """Tests for the moment scoring system."""

    def test_visual_score_sharp_vs_blurry(self, moment_ranker):
        """Sharp images should score higher than blurry ones."""
        sharp = VisualAnalysis(scene_id="s1", blur_score=0.1, composition_score=0.8)
        blurry = VisualAnalysis(scene_id="s2", blur_score=0.9, composition_score=0.8)

        sharp_score = moment_ranker._calc_visual_score(sharp)
        blurry_score = moment_ranker._calc_visual_score(blurry)

        assert sharp_score > blurry_score

    def test_audio_score_with_vow_keywords(self, moment_ranker):
        """Scenes with vow keywords should score higher."""
        with_vows = AudioAnalysis(
            scene_id="s1",
            has_speech=True,
            speech_ratio=0.8,
            vow_keywords_found=["i do", "forever"],
            avg_energy=0.05,
        )
        without_vows = AudioAnalysis(
            scene_id="s2",
            has_speech=True,
            speech_ratio=0.8,
            vow_keywords_found=[],
            avg_energy=0.05,
        )

        vows_score = moment_ranker._calc_audio_score(with_vows)
        no_vows_score = moment_ranker._calc_audio_score(without_vows)

        assert vows_score > no_vows_score

    def test_none_analysis_gives_neutral_score(self, moment_ranker):
        """None analysis should return a neutral default score."""
        score = moment_ranker._calc_visual_score(None)
        assert score == 0.3  # neutral default

    def test_narrative_score_assigned_phase(self, moment_ranker, sample_arc):
        """Scenes assigned to a phase should score higher."""
        classification = SceneClassification(
            scene_id="test",
            primary_type=SceneType.VOWS,
            confidence=0.9,
        )

        assigned_score = moment_ranker._calc_narrative_score(
            classification, sample_arc, NarrativePhase.SACRED_MOMENTS,
        )
        unassigned_score = moment_ranker._calc_narrative_score(
            classification, sample_arc, None,
        )

        assert assigned_score > unassigned_score


class TestEditDecisionGenerator:
    """Tests for EDL generation."""

    def test_trim_to_target_within_tolerance(self, edl_generator):
        """Decisions within tolerance should not be modified."""
        decisions = [
            EditDecision(
                scene_id="s1", source_file="v.mp4",
                start_time=0, end_time=60, duration=60,
                phase=NarrativePhase.ANTICIPATION,
                scene_type=SceneType.PREPARATION,
                score=0.8, order=0,
            ),
            EditDecision(
                scene_id="s2", source_file="v.mp4",
                start_time=100, end_time=160, duration=60,
                phase=NarrativePhase.SACRED_MOMENTS,
                scene_type=SceneType.VOWS,
                score=0.9, order=1,
            ),
            EditDecision(
                scene_id="s3", source_file="v.mp4",
                start_time=200, end_time=260, duration=60,
                phase=NarrativePhase.CELEBRATION,
                scene_type=SceneType.FIRST_DANCE,
                score=0.7, order=2,
            ),
        ]

        # Total = 180s, target = 180s — should not change
        result = edl_generator._trim_to_target(decisions, 180, 10)
        total = sum(d.duration for d in result)
        assert abs(total - 180) <= 10

    def test_edl_model(self):
        """EDL model should calculate total duration."""
        edl = EditDecisionList(
            narrative_arc="test",
            target_duration=180,
            decisions=[
                EditDecision(
                    scene_id="s1", source_file="v.mp4",
                    start_time=0, end_time=10, duration=10,
                    phase=NarrativePhase.ANTICIPATION,
                    scene_type=SceneType.PREPARATION,
                ),
                EditDecision(
                    scene_id="s2", source_file="v.mp4",
                    start_time=50, end_time=60, duration=10,
                    phase=NarrativePhase.SACRED_MOMENTS,
                    scene_type=SceneType.VOWS,
                ),
            ],
        )

        assert edl.total_duration() == 20
