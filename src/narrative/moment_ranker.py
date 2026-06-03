"""
Moment ranking module.

Scores and ranks each scene across multiple quality dimensions
to determine which moments deserve to be in the highlight film.
"""

from config.settings import get_settings
from src.core.logger import get_logger
from src.core.schemas import (
    AudioAnalysis,
    EmotionType,
    MomentScore,
    NarrativeArc,
    NarrativePhase,
    Scene,
    SceneClassification,
    SceneType,
    VisualAnalysis,
)

logger = get_logger("moment_ranker")

# Scene types that are especially important for wedding highlights
HIGH_PRIORITY_TYPES = {
    SceneType.VOWS,
    SceneType.FIRST_KISS,
    SceneType.FIRST_DANCE,
    SceneType.RING_EXCHANGE,
    SceneType.EMOTIONAL_REACTION,
}

# Emotions that indicate highlight-worthy moments
HIGHLIGHT_EMOTIONS = {
    EmotionType.HAPPY: 0.8,
    EmotionType.SAD: 0.7,  # happy tears at weddings
    EmotionType.SURPRISE: 0.6,
}


class MomentRanker:
    """
    Scores and ranks scenes for inclusion in the highlight film.

    Scoring dimensions:
    1. Visual Quality — sharpness, composition, brightness
    2. Audio Quality — speech clarity, energy level
    3. Emotional Intensity — face emotions, audio energy peaks
    4. Narrative Relevance — how well the scene fits the arc
    """

    def __init__(self):
        self.settings = get_settings()

    def rank_moments(
        self,
        scenes: list[Scene],
        visual_analyses: list[VisualAnalysis],
        audio_analyses: list[AudioAnalysis],
        classifications: list[SceneClassification],
        arc: NarrativeArc,
        phase_assignments: dict[str, NarrativePhase | None],
    ) -> list[MomentScore]:
        """
        Score and rank all scenes.

        Args:
            scenes: All detected scenes.
            visual_analyses: Visual analysis per scene.
            audio_analyses: Audio analysis per scene.
            classifications: Scene classifications.
            arc: The narrative arc being used.
            phase_assignments: Mapping of scene_id to assigned phase.

        Returns:
            List of MomentScore sorted by total score (descending).
        """
        logger.info(f"Ranking {len(scenes)} moments...")

        # Build lookup maps
        visual_map = {v.scene_id: v for v in visual_analyses}
        audio_map = {a.scene_id: a for a in audio_analyses}
        class_map = {c.scene_id: c for c in classifications}

        scores = []

        for scene in scenes:
            visual = visual_map.get(scene.scene_id)
            audio = audio_map.get(scene.scene_id)
            classification = class_map.get(scene.scene_id)
            assigned_phase = phase_assignments.get(scene.scene_id)

            moment = self._score_moment(
                scene, visual, audio, classification, arc, assigned_phase,
            )
            scores.append(moment)

        # Sort by total score descending
        scores.sort(key=lambda m: m.total_score, reverse=True)

        # Log top moments
        logger.info("  Top 10 moments:")
        for i, m in enumerate(scores[:10]):
            phase_str = m.assigned_phase.value if m.assigned_phase else "unassigned"
            type_str = m.classification.primary_type.value if m.classification else "unknown"
            logger.info(
                f"    {i + 1}. [{phase_str}] {type_str} "
                f"(score: {m.total_score:.3f}, t={m.scene.start_time:.1f}s)"
            )

        return scores

    def _score_moment(
        self,
        scene: Scene,
        visual: VisualAnalysis | None,
        audio: AudioAnalysis | None,
        classification: SceneClassification | None,
        arc: NarrativeArc,
        assigned_phase: NarrativePhase | None,
    ) -> MomentScore:
        """Calculate composite score for a single moment."""
        visual_score = self._calc_visual_score(visual)
        audio_score = self._calc_audio_score(audio)
        emotional_score = self._calc_emotional_score(visual, audio)
        narrative_score = self._calc_narrative_score(
            classification, arc, assigned_phase,
        )

        # Weighted combination
        total = (
            visual_score * self.settings.weight_visual
            + audio_score * self.settings.weight_audio
            + emotional_score * self.settings.weight_emotional
            + narrative_score * self.settings.weight_narrative
        )

        # Bonus for high-priority scene types
        if classification and classification.primary_type in HIGH_PRIORITY_TYPES:
            total *= 1.3

        # Penalize very short or very long scenes
        if scene.duration < 2.0:
            total *= 0.5
        elif scene.duration > 30.0:
            total *= 0.8

        return MomentScore(
            scene_id=scene.scene_id,
            scene=scene,
            visual_score=visual_score,
            audio_score=audio_score,
            emotional_score=emotional_score,
            narrative_score=narrative_score,
            total_score=min(total, 1.0),
            assigned_phase=assigned_phase,
            classification=classification,
        )

    def _calc_visual_score(self, visual: VisualAnalysis | None) -> float:
        """Score visual quality of a scene."""
        if visual is None:
            return 0.3  # neutral default

        score = 0.0

        # Composition (rule of thirds)
        score += visual.composition_score * 0.3

        # Sharpness (penalize blurry shots)
        sharpness = 1.0 - visual.blur_score
        score += sharpness * 0.3

        # Good brightness (not too dark, not too bright)
        brightness_quality = 1.0 - abs(visual.brightness - 0.45) * 2
        score += max(brightness_quality, 0) * 0.2

        # Face presence (wedding videos should have faces)
        if visual.face_count > 0:
            score += 0.2
        elif visual.face_count == 0:
            score += 0.05

        return min(score, 1.0)

    def _calc_audio_score(self, audio: AudioAnalysis | None) -> float:
        """Score audio quality and content."""
        if audio is None:
            return 0.3

        score = 0.0

        # Speech presence is valuable
        if audio.has_speech:
            score += 0.3
            # Higher speech ratio = more speech content
            score += audio.speech_ratio * 0.2

        # Vow keywords are very valuable
        if audio.vow_keywords_found:
            score += min(len(audio.vow_keywords_found) * 0.15, 0.3)

        # Audio energy (not too quiet, not distorted)
        if 0.01 < audio.avg_energy < 0.3:
            score += 0.2

        return min(score, 1.0)

    def _calc_emotional_score(
        self, visual: VisualAnalysis | None, audio: AudioAnalysis | None,
    ) -> float:
        """Score the emotional intensity of a moment."""
        score = 0.0

        # Face emotions
        if visual and visual.dominant_emotion:
            emotion_weight = HIGHLIGHT_EMOTIONS.get(visual.dominant_emotion, 0.3)
            score += emotion_weight * 0.5

        # Audio energy peaks indicate emotional moments
        if audio:
            if audio.peak_energy > 0.1:
                score += 0.2
            if audio.vow_keywords_found:
                score += 0.3  # vows are inherently emotional

        # Emotional face count
        if visual:
            emotional_faces = [
                f for f in visual.faces
                if f.emotion in (EmotionType.HAPPY, EmotionType.SAD, EmotionType.SURPRISE)
            ]
            if emotional_faces:
                score += min(len(emotional_faces) * 0.1, 0.3)

        return min(score, 1.0)

    def _calc_narrative_score(
        self,
        classification: SceneClassification | None,
        arc: NarrativeArc,
        assigned_phase: NarrativePhase | None,
    ) -> float:
        """Score how well a scene fits the narrative arc."""
        if classification is None:
            return 0.1

        score = 0.0

        # Scene has an assigned phase in the arc
        if assigned_phase is not None:
            score += 0.4

            # Check if it's a preferred type for that phase
            for phase_def in arc.phases:
                if phase_def.phase == assigned_phase:
                    if classification.primary_type in phase_def.preferred_scene_types:
                        score += 0.3
                    break

        # Classification confidence boost
        score += classification.confidence * 0.2

        # Known scene types are better than UNKNOWN
        if classification.primary_type != SceneType.UNKNOWN:
            score += 0.1

        return min(score, 1.0)
