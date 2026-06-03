"""
Edit Decision List (EDL) generator.

Takes ranked moments and a narrative arc, then generates a
complete edit decision list that specifies exactly which clips
to include, in what order, with what transitions, and for how
long — all while respecting the target duration.
"""

import json
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src.core.exceptions import EditDecisionError
from src.core.logger import get_logger
from src.core.schemas import (
    EditDecision,
    EditDecisionList,
    MomentScore,
    NarrativeArc,
    NarrativePhase,
    TransitionType,
)

logger = get_logger("edit_decision")


class EditDecisionGenerator:
    """
    Generates an Edit Decision List from ranked moments.

    The EDL defines the exact sequence of clips that make up
    the final highlight film, ensuring:
    - Target duration is met (±tolerance)
    - Narrative phases are balanced according to the arc
    - Best camera angles are selected
    - No duplicate moments appear
    - Smooth transitions connect clips
    """

    def __init__(self):
        self.settings = get_settings()

    def generate(
        self,
        ranked_moments: list[MomentScore],
        arc: NarrativeArc,
    ) -> EditDecisionList:
        """
        Generate a complete EDL from ranked moments and narrative arc.

        Args:
            ranked_moments: Moments sorted by score (descending).
            arc: The narrative arc defining phase structure.

        Returns:
            EditDecisionList ready for the assembly engine.
        """
        target = self.settings.target_duration
        tolerance = self.settings.duration_tolerance

        logger.info(
            f"Generating EDL — target: {target}s (±{tolerance}s), "
            f"arc: {arc.name}, moments: {len(ranked_moments)}"
        )

        # Step 1: Allocate moments to phases
        phase_buckets = self._allocate_to_phases(ranked_moments, arc)

        # Step 2: Select best moments per phase within duration budget
        selected = self._select_within_budget(phase_buckets, arc, target)

        # Step 3: Order clips by narrative phase sequence
        ordered = self._order_by_narrative(selected, arc)

        # Step 4: Assign transitions
        decisions = self._assign_transitions(ordered, arc)

        # Step 5: Trim to fit target duration
        decisions = self._trim_to_target(decisions, target, tolerance)

        # Build the EDL
        edl = EditDecisionList(
            narrative_arc=arc.arc_id,
            target_duration=float(target),
            actual_duration=sum(d.duration for d in decisions),
            decisions=decisions,
        )

        logger.info(
            f"  ✓ EDL generated: {len(decisions)} clips, "
            f"{edl.actual_duration:.1f}s total "
            f"(target: {target}s)"
        )

        # Log phase breakdown
        self._log_phase_breakdown(decisions, arc)

        return edl

    def _allocate_to_phases(
        self,
        moments: list[MomentScore],
        arc: NarrativeArc,
    ) -> dict[NarrativePhase, list[MomentScore]]:
        """Group moments into their assigned narrative phases."""
        buckets: dict[NarrativePhase, list[MomentScore]] = {
            phase.phase: [] for phase in arc.phases
        }

        unassigned = []

        for moment in moments:
            if moment.assigned_phase and moment.assigned_phase in buckets:
                buckets[moment.assigned_phase].append(moment)
            else:
                unassigned.append(moment)

        # Try to assign unassigned moments to phases that need more content
        for moment in unassigned:
            # Find phase with fewest moments
            emptiest = min(buckets, key=lambda p: len(buckets[p]))
            buckets[emptiest].append(moment)

        for phase, moments_list in buckets.items():
            logger.info(f"  Phase '{phase.value}': {len(moments_list)} candidate moments")

        return buckets

    def _select_within_budget(
        self,
        phase_buckets: dict[NarrativePhase, list[MomentScore]],
        arc: NarrativeArc,
        total_target: float,
    ) -> list[MomentScore]:
        """Select the best moments per phase while respecting duration budgets."""
        selected = []
        used_scene_ids = set()

        for phase_def in arc.phases:
            phase = phase_def.phase
            candidates = phase_buckets.get(phase, [])
            budget = phase_def.target_duration

            # Sort candidates by score (highest first)
            candidates.sort(key=lambda m: m.total_score, reverse=True)

            phase_duration = 0.0
            phase_clips = []

            for moment in candidates:
                # Skip if this scene was already used
                if moment.scene_id in used_scene_ids:
                    continue

                clip_duration = min(moment.scene.duration, budget - phase_duration)
                clip_duration = max(clip_duration, 2.0)  # minimum 2s per clip

                if phase_duration + clip_duration > phase_def.max_duration:
                    continue

                moment_copy = moment.model_copy()
                phase_clips.append(moment_copy)
                phase_duration += clip_duration
                used_scene_ids.add(moment.scene_id)

                if phase_duration >= phase_def.min_duration:
                    # We have enough for this phase
                    if phase_duration >= phase_def.target_duration * 0.8:
                        break

            selected.extend(phase_clips)

        return selected

    def _order_by_narrative(
        self,
        moments: list[MomentScore],
        arc: NarrativeArc,
    ) -> list[MomentScore]:
        """
        Order selected moments according to the narrative arc phase sequence.
        Within each phase, order by timestamp (chronological).
        """
        phase_order = {
            phase_def.phase: idx
            for idx, phase_def in enumerate(arc.phases)
        }

        def sort_key(m: MomentScore):
            phase_idx = phase_order.get(m.assigned_phase, 999)
            return (phase_idx, m.scene.start_time)

        return sorted(moments, key=sort_key)

    def _assign_transitions(
        self,
        moments: list[MomentScore],
        arc: NarrativeArc,
    ) -> list[EditDecision]:
        """Convert moments to edit decisions with appropriate transitions."""
        phase_defs = {p.phase: p for p in arc.phases}
        decisions = []

        for i, moment in enumerate(moments):
            scene = moment.scene
            classification = moment.classification

            # Determine clip duration
            clip_duration = min(scene.duration, 15.0)  # cap at 15s per clip
            clip_duration = max(clip_duration, 2.0)  # minimum 2s

            # Determine transitions
            phase_def = phase_defs.get(moment.assigned_phase)
            transition_in = TransitionType.CUT
            transition_out = TransitionType.CROSSFADE

            if phase_def:
                if i == 0:  # first clip
                    transition_in = phase_def.transition_in
                elif i > 0 and moments[i - 1].assigned_phase != moment.assigned_phase:
                    # Phase change — use the phase's transition
                    transition_in = phase_def.transition_in

                if i == len(moments) - 1:  # last clip
                    transition_out = phase_def.transition_out

            decision = EditDecision(
                scene_id=moment.scene_id,
                source_file=scene.source_file,
                start_time=scene.start_time,
                end_time=scene.start_time + clip_duration,
                duration=clip_duration,
                phase=moment.assigned_phase or NarrativePhase.CELEBRATION,
                scene_type=(
                    classification.primary_type if classification
                    else moment.scene.camera_id
                ),
                camera_id=scene.camera_id,
                transition_in=transition_in,
                transition_out=transition_out,
                score=moment.total_score,
                order=i,
            )
            decisions.append(decision)

        return decisions

    def _trim_to_target(
        self,
        decisions: list[EditDecision],
        target: float,
        tolerance: float,
    ) -> list[EditDecision]:
        """
        Adjust clip durations to hit the target total duration.
        Removes lowest-scored clips or trims durations as needed.
        """
        if not decisions:
            return decisions

        total = sum(d.duration for d in decisions)

        # If we're within tolerance, we're good
        if abs(total - target) <= tolerance:
            return decisions

        # If too long, trim from lowest-scored clips
        if total > target + tolerance:
            excess = total - target

            # Sort by score to find which to trim
            by_score = sorted(
                range(len(decisions)),
                key=lambda i: decisions[i].score,
            )

            for idx in by_score:
                if excess <= 0:
                    break

                d = decisions[idx]
                max_trim = d.duration - 2.0  # keep at least 2s

                if max_trim > 0:
                    trim_amount = min(max_trim, excess)
                    d.duration -= trim_amount
                    d.end_time = d.start_time + d.duration
                    excess -= trim_amount

            # If still too long, remove lowest-scored clips
            if sum(d.duration for d in decisions) > target + tolerance:
                decisions.sort(key=lambda d: d.score, reverse=True)
                while (
                    len(decisions) > 3
                    and sum(d.duration for d in decisions) > target + tolerance
                ):
                    decisions.pop()

                # Re-sort by order
                decisions.sort(key=lambda d: d.order)

        # If too short, extend highest-scored clips
        elif total < target - tolerance:
            deficit = target - total

            by_score = sorted(
                range(len(decisions)),
                key=lambda i: -decisions[i].score,
            )

            for idx in by_score:
                if deficit <= 0:
                    break

                d = decisions[idx]
                # Find original scene duration
                original_remaining = 15.0 - d.duration  # max 15s per clip
                if original_remaining > 0:
                    extend = min(original_remaining, deficit)
                    d.duration += extend
                    d.end_time = d.start_time + d.duration
                    deficit -= extend

        # Update order indices
        for i, d in enumerate(decisions):
            d.order = i

        return decisions

    def export_edl_json(
        self, edl: EditDecisionList, output_path: str | Path
    ) -> Path:
        """Export the EDL as a JSON file for inspection."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = edl.model_dump(mode="json")

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"  EDL exported to: {path}")
        return path

    def _log_phase_breakdown(
        self, decisions: list[EditDecision], arc: NarrativeArc
    ) -> None:
        """Log a breakdown of clips per narrative phase."""
        phase_stats: dict[str, dict] = {}

        for d in decisions:
            phase_name = d.phase.value
            if phase_name not in phase_stats:
                phase_stats[phase_name] = {"clips": 0, "duration": 0.0}
            phase_stats[phase_name]["clips"] += 1
            phase_stats[phase_name]["duration"] += d.duration

        logger.info("  Phase breakdown:")
        for phase_def in arc.phases:
            stats = phase_stats.get(phase_def.phase.value, {"clips": 0, "duration": 0.0})
            logger.info(
                f"    {phase_def.name}: {stats['clips']} clips, "
                f"{stats['duration']:.1f}s "
                f"(target: {phase_def.target_duration}s)"
            )
