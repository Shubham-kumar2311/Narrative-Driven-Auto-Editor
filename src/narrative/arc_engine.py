"""
Narrative arc engine.

Loads narrative arc definitions from YAML and maps classified
scenes to story phases. Ensures the highlight film follows
a coherent emotional journey.
"""

from pathlib import Path
from typing import Optional

import yaml

from config.settings import get_settings
from src.core.exceptions import NarrativeError
from src.core.logger import get_logger
from src.core.schemas import (
    NarrativeArc,
    NarrativePhase,
    PhaseDefinition,
    SceneClassification,
    SceneType,
    TransitionType,
)

logger = get_logger("arc_engine")

# Default mapping: which scene types belong to which narrative phase
SCENE_TO_PHASE_MAP: dict[SceneType, list[NarrativePhase]] = {
    SceneType.PREPARATION: [NarrativePhase.ANTICIPATION],
    SceneType.PROCESSIONAL: [NarrativePhase.ARRIVAL],
    SceneType.CEREMONY: [NarrativePhase.SACRED_MOMENTS],
    SceneType.VOWS: [NarrativePhase.SACRED_MOMENTS],
    SceneType.RING_EXCHANGE: [NarrativePhase.SACRED_MOMENTS],
    SceneType.FIRST_KISS: [NarrativePhase.THE_PROMISE],
    SceneType.RECESSIONAL: [NarrativePhase.THE_PROMISE],
    SceneType.FIRST_DANCE: [NarrativePhase.CELEBRATION, NarrativePhase.FINALE],
    SceneType.SPEECHES: [NarrativePhase.CELEBRATION],
    SceneType.CAKE_CUTTING: [NarrativePhase.CELEBRATION],
    SceneType.BOUQUET_TOSS: [NarrativePhase.CELEBRATION],
    SceneType.RECEPTION: [NarrativePhase.CELEBRATION],
    SceneType.EMOTIONAL_REACTION: [
        NarrativePhase.SACRED_MOMENTS,
        NarrativePhase.THE_PROMISE,
        NarrativePhase.ANTICIPATION,
    ],
    SceneType.CANDID: [
        NarrativePhase.ANTICIPATION,
        NarrativePhase.FINALE,
    ],
    SceneType.GROUP_PHOTO: [NarrativePhase.CELEBRATION],
    SceneType.UNKNOWN: [],
}


class NarrativeArcEngine:
    """
    Manages narrative arc definitions and maps scenes to story phases.

    Loads arc definitions from YAML, validates them, and provides
    methods for assigning scenes to the right phase based on their
    classification.
    """

    def __init__(self):
        self.settings = get_settings()
        self.arcs: dict[str, NarrativeArc] = {}
        self._load_arcs()

    def _load_arcs(self) -> None:
        """Load narrative arc definitions from the YAML config file."""
        yaml_path = Path(self.settings.narrative_arcs_file)

        if not yaml_path.exists():
            logger.warning(f"Narrative arcs file not found: {yaml_path}")
            logger.info("Using built-in default arc")
            self.arcs["journey_of_love"] = self._default_arc()
            return

        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            arcs_data = data.get("arcs", {})

            for arc_id, arc_def in arcs_data.items():
                phases = []
                for phase_def in arc_def.get("phases", []):
                    phases.append(PhaseDefinition(
                        phase=NarrativePhase(phase_def["phase"]),
                        name=phase_def["name"],
                        target_duration=phase_def["target_duration"],
                        min_duration=phase_def.get("min_duration", 5.0),
                        max_duration=phase_def.get("max_duration", 60.0),
                        preferred_scene_types=[
                            SceneType(st) for st in phase_def.get("preferred_scene_types", [])
                        ],
                        emotion_target=phase_def.get("emotion_target", "neutral"),
                        transition_in=TransitionType(phase_def.get("transition_in", "cut")),
                        transition_out=TransitionType(phase_def.get("transition_out", "crossfade")),
                    ))

                arc = NarrativeArc(
                    arc_id=arc_id,
                    name=arc_def["name"],
                    description=arc_def.get("description", ""),
                    total_duration=arc_def.get("total_duration", 180),
                    phases=phases,
                )
                self.arcs[arc_id] = arc

            logger.info(f"Loaded {len(self.arcs)} narrative arc(s): {list(self.arcs.keys())}")

        except Exception as e:
            logger.warning(f"Failed to load narrative arcs: {e}")
            self.arcs["journey_of_love"] = self._default_arc()

    def get_arc(self, arc_id: Optional[str] = None) -> NarrativeArc:
        """
        Get a narrative arc by ID.

        Args:
            arc_id: The arc identifier. Uses default if None.

        Returns:
            The NarrativeArc definition.

        Raises:
            NarrativeError: If the arc is not found.
        """
        arc_id = arc_id or self.settings.default_narrative_arc

        if arc_id not in self.arcs:
            available = list(self.arcs.keys())
            raise NarrativeError(
                f"Narrative arc '{arc_id}' not found. Available: {available}"
            )

        return self.arcs[arc_id]

    def map_scene_to_phase(
        self,
        classification: SceneClassification,
        arc: NarrativeArc,
    ) -> Optional[NarrativePhase]:
        """
        Determine which narrative phase a scene belongs to.

        First checks the arc's preferred scene types per phase,
        then falls back to the global SCENE_TO_PHASE_MAP.

        Args:
            classification: The scene's AI classification.
            arc: The active narrative arc.

        Returns:
            The best matching NarrativePhase, or None if no match.
        """
        scene_type = classification.primary_type

        # First: check arc-specific preferences
        for phase_def in arc.phases:
            if scene_type in phase_def.preferred_scene_types:
                return phase_def.phase

        # Second: check secondary types
        for secondary_type in classification.secondary_types:
            for phase_def in arc.phases:
                if secondary_type in phase_def.preferred_scene_types:
                    return phase_def.phase

        # Third: use global mapping
        possible_phases = SCENE_TO_PHASE_MAP.get(scene_type, [])
        arc_phase_ids = {p.phase for p in arc.phases}

        for phase in possible_phases:
            if phase in arc_phase_ids:
                return phase

        return None

    def list_arcs(self) -> list[dict]:
        """List all available narrative arcs with summaries."""
        return [
            {
                "id": arc_id,
                "name": arc.name,
                "description": arc.description,
                "phases": len(arc.phases),
                "duration": arc.total_duration,
            }
            for arc_id, arc in self.arcs.items()
        ]

    def _default_arc(self) -> NarrativeArc:
        """Built-in fallback: The Journey of Love."""
        return NarrativeArc(
            arc_id="journey_of_love",
            name="The Journey of Love",
            description="Classic wedding narrative from anticipation to celebration",
            total_duration=180,
            phases=[
                PhaseDefinition(
                    phase=NarrativePhase.ANTICIPATION,
                    name="Anticipation",
                    target_duration=30,
                    preferred_scene_types=[SceneType.PREPARATION, SceneType.CANDID],
                    transition_in=TransitionType.FADE_FROM_BLACK,
                ),
                PhaseDefinition(
                    phase=NarrativePhase.ARRIVAL,
                    name="The Arrival",
                    target_duration=20,
                    preferred_scene_types=[SceneType.PROCESSIONAL],
                ),
                PhaseDefinition(
                    phase=NarrativePhase.SACRED_MOMENTS,
                    name="Sacred Moments",
                    target_duration=50,
                    preferred_scene_types=[
                        SceneType.CEREMONY, SceneType.VOWS,
                        SceneType.RING_EXCHANGE, SceneType.EMOTIONAL_REACTION,
                    ],
                ),
                PhaseDefinition(
                    phase=NarrativePhase.THE_PROMISE,
                    name="The Promise",
                    target_duration=20,
                    preferred_scene_types=[SceneType.FIRST_KISS, SceneType.RECESSIONAL],
                ),
                PhaseDefinition(
                    phase=NarrativePhase.CELEBRATION,
                    name="Celebration",
                    target_duration=40,
                    preferred_scene_types=[
                        SceneType.FIRST_DANCE, SceneType.SPEECHES,
                        SceneType.RECEPTION, SceneType.CAKE_CUTTING,
                    ],
                ),
                PhaseDefinition(
                    phase=NarrativePhase.FINALE,
                    name="Finale",
                    target_duration=20,
                    preferred_scene_types=[SceneType.CANDID, SceneType.FIRST_DANCE],
                    transition_out=TransitionType.FADE_TO_BLACK,
                ),
            ],
        )
