"""
Agent orchestrator module.

The main brain of the auto-editor. Coordinates all pipeline stages
in sequence, handles errors and retries, tracks state, and produces
the final highlight film.

Can operate autonomously or with Gemini LLM reasoning for
intelligent decision-making at each stage.
"""

import json
import time
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src.core.exceptions import AgentError, AutoEditorError
from src.core.logger import get_logger, log_stage, setup_logging
from src.core.schemas import (
    EditDecisionList,
    HighlightFilm,
    PipelineState,
)
from src.agent.tools import AgentTools

logger = get_logger("orchestrator")


class AutoEditorAgent:
    """
    The main AI agent that orchestrates the entire editing pipeline.

    Stages:
    1. INGEST  — Load and validate input footage
    2. PREPROCESS — Generate proxies, extract audio, sample frames
    3. DETECT — Find scene boundaries
    4. ANALYZE_AUDIO — Transcribe, detect vows, measure energy
    5. ANALYZE_VISUAL — Detect faces, emotions, composition
    6. CLASSIFY — AI-powered scene classification
    7. NARRATE — Map to narrative arc, rank moments
    8. DECIDE — Generate edit decision list
    9. RENDER — Assemble and render final highlight film

    The agent can also operate in dry-run mode (stages 1-8 only),
    producing an EDL without rendering.
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str = "./output",
        narrative_arc: str = "journey_of_love",
        target_duration: int = 180,
        dry_run: bool = False,
        verbose: bool = False,
    ):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.narrative_arc = narrative_arc
        self.target_duration = target_duration
        self.dry_run = dry_run
        self.verbose = verbose

        # Initialize settings
        self.settings = get_settings()
        self.settings.target_duration = target_duration
        self.settings.output_dir = Path(output_dir)

        # Setup logging
        log_level = "DEBUG" if verbose else self.settings.log_level
        setup_logging(
            level=log_level,
            log_file=str(Path(output_dir) / "auto_editor.log"),
        )

        # Pipeline state
        self.state = PipelineState()
        self.tools = AgentTools()
        self.work_dir = Path(output_dir) / "temp"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> HighlightFilm | EditDecisionList:
        """
        Execute the full editing pipeline.

        Returns:
            HighlightFilm if rendered, EditDecisionList if dry-run.
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("  NARRATIVE-DRIVEN AUTO-EDITOR")
        logger.info("=" * 60)
        logger.info(f"  Input:     {self.input_dir}")
        logger.info(f"  Output:    {self.output_dir}")
        logger.info(f"  Arc:       {self.narrative_arc}")
        logger.info(f"  Duration:  {self.target_duration}s")
        logger.info(f"  Dry run:   {self.dry_run}")
        logger.info("=" * 60)

        try:
            # Stage 1: Ingest
            self._run_stage("INGEST", self._stage_ingest)

            # Stage 2: Preprocess
            self._run_stage("PREPROCESS", self._stage_preprocess)

            # Stage 3: Scene Detection
            self._run_stage("SCENE DETECTION", self._stage_detect)

            # Stage 4: Audio Analysis
            self._run_stage("AUDIO ANALYSIS", self._stage_audio)

            # Stage 5: Visual Analysis
            self._run_stage("VISUAL ANALYSIS", self._stage_visual)

            # Stage 6: Classification
            self._run_stage("SCENE CLASSIFICATION", self._stage_classify)

            # Stage 7: Narrative Mapping
            self._run_stage("NARRATIVE MAPPING", self._stage_narrate)

            # Stage 8: EDL Generation
            self._run_stage("EDL GENERATION", self._stage_edl)

            # Stage 9: Render (unless dry-run)
            if not self.dry_run:
                self._run_stage("RENDER", self._stage_render)
            else:
                logger.info("\n  DRY RUN — Skipping render stage")
                # Export EDL as JSON
                self.tools.export_edl_json(
                    self.state.edl,
                    str(Path(self.output_dir) / "edl.json"),
                )

            elapsed = time.time() - start_time
            logger.info(f"\n{'=' * 60}")
            logger.info(f"  PIPELINE COMPLETE — {elapsed:.1f}s total")
            logger.info(f"{'=' * 60}")

            if self.state.highlight_film:
                return self.state.highlight_film
            return self.state.edl

        except AutoEditorError as e:
            self.state.errors.append(str(e))
            logger.error(f"Pipeline failed at stage '{e.stage}': {e}")
            raise
        except Exception as e:
            self.state.errors.append(str(e))
            logger.error(f"Unexpected error: {e}")
            raise AgentError(f"Pipeline failed: {e}")

    def _run_stage(self, name: str, stage_fn) -> None:
        """Execute a pipeline stage with logging and error tracking."""
        log_stage(name, "STARTING")
        self.state.current_stage = name.lower().replace(" ", "_")

        try:
            stage_fn()
            log_stage(name, "COMPLETE")
        except AutoEditorError:
            log_stage(name, "FAILED")
            raise
        except Exception as e:
            log_stage(name, "FAILED")
            raise AgentError(f"Stage '{name}' failed: {e}")

    # ── Pipeline Stages ────────────────────────────────────────────────────

    def _stage_ingest(self) -> None:
        """Stage 1: Load input videos."""
        result = self.tools.ingest_video(self.input_dir)
        self.state.video_metadata = result["metadata"]
        logger.info(
            f"  Loaded {result['videos_loaded']} video(s), "
            f"total duration: {result['total_duration']:.0f}s"
        )

    def _stage_preprocess(self) -> None:
        """Stage 2: Generate proxies, extract audio, sample frames."""
        result = self.tools.preprocess_videos(
            self.state.video_metadata,
            work_dir=str(self.work_dir),
        )
        self._preprocessed = result["preprocessed"]

    def _stage_detect(self) -> None:
        """Stage 3: Detect scene boundaries."""
        result = self.tools.detect_scenes(self._preprocessed)
        self.state.scenes = result["scenes"]
        logger.info(f"  {result['scenes_detected']} scenes detected")

    def _stage_audio(self) -> None:
        """Stage 4: Analyze audio for each scene."""
        all_audio = []

        for camera_id, data in self._preprocessed.items():
            audio_path = str(data["audio_path"])
            camera_scenes = [
                s for s in self.state.scenes if s.camera_id == camera_id
            ]

            if camera_scenes:
                result = self.tools.analyze_audio(audio_path, camera_scenes)
                all_audio.extend(result["analyses"])
                logger.info(
                    f"  {camera_id}: {result['speech_scenes']} speech scenes, "
                    f"{result['vow_scenes']} vow scenes"
                )

        self.state.audio_analyses = all_audio

    def _stage_visual(self) -> None:
        """Stage 5: Analyze visual content of each scene."""
        result = self.tools.analyze_visuals(self.state.scenes)
        self.state.visual_analyses = result["analyses"]
        logger.info(f"  {result['total_faces_detected']} faces detected total")

    def _stage_classify(self) -> None:
        """Stage 6: Classify scenes into wedding categories."""
        result = self.tools.classify_scenes(
            self.state.scenes,
            self.state.visual_analyses,
            self.state.audio_analyses,
        )
        self.state.classifications = result["classifications"]

    def _stage_narrate(self) -> None:
        """Stage 7: Map to narrative arc and rank moments."""
        # Load the narrative arc
        arc_result = self.tools.load_narrative_arc(self.narrative_arc)
        arc = arc_result["arc"]
        logger.info(f"  Using narrative arc: {arc.name}")

        # Map scenes to phases
        phase_result = self.tools.map_scenes_to_phases(
            self.state.classifications, arc,
        )
        phase_map = phase_result["phase_map"]
        logger.info(
            f"  {phase_result['assigned_to_phase']} scenes assigned to phases, "
            f"{phase_result['unassigned']} unassigned"
        )

        # Rank all moments
        rank_result = self.tools.rank_moments(
            self.state.scenes,
            self.state.visual_analyses,
            self.state.audio_analyses,
            self.state.classifications,
            arc,
            phase_map,
        )
        self.state.moment_scores = rank_result["scores"]
        self._arc = arc

    def _stage_edl(self) -> None:
        """Stage 8: Generate the edit decision list."""
        result = self.tools.generate_edl(self.state.moment_scores, self._arc)
        self.state.edl = result["edl"]
        logger.info(
            f"  EDL: {result['clips_in_edl']} clips, "
            f"{result['total_duration']:.1f}s total"
        )

    def _stage_render(self) -> None:
        """Stage 9: Render the final highlight film."""
        result = self.tools.render_highlight(
            self.state.edl,
            work_dir=str(self.work_dir),
        )
        self.state.highlight_film = result["result"]

    # ── Utility Methods ────────────────────────────────────────────────────

    def get_state_summary(self) -> dict:
        """Get a summary of the current pipeline state."""
        return {
            "current_stage": self.state.current_stage,
            "videos_loaded": len(self.state.video_metadata),
            "scenes_detected": len(self.state.scenes),
            "scenes_analyzed_visual": len(self.state.visual_analyses),
            "scenes_analyzed_audio": len(self.state.audio_analyses),
            "scenes_classified": len(self.state.classifications),
            "moments_ranked": len(self.state.moment_scores),
            "edl_clips": len(self.state.edl.decisions) if self.state.edl else 0,
            "highlight_rendered": self.state.highlight_film is not None,
            "errors": self.state.errors,
        }

    def save_state(self, path: Optional[str] = None) -> Path:
        """Save the pipeline state to a JSON file."""
        if path is None:
            path = str(Path(self.output_dir) / "pipeline_state.json")

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        data = self.state.model_dump(mode="json")

        with open(output, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"Pipeline state saved to: {output}")
        return output
