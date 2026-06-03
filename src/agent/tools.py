"""
Agent tool definitions.

Each tool wraps a pipeline module function, providing a clean
interface that the orchestrator (or an LLM agent) can call.
Tools handle error wrapping and return structured results.
"""

from pathlib import Path
from typing import Any, Optional

from src.core.logger import get_logger

logger = get_logger("tools")


class AgentTools:
    """
    Collection of tools available to the agent orchestrator.

    Each tool is a self-contained action that the agent can invoke.
    Tools are designed to be stateless — all state is passed in
    and results are returned.
    """

    def __init__(self):
        self._components = {}

    def _get_or_create(self, name: str, factory):
        """Lazy-create and cache pipeline components."""
        if name not in self._components:
            self._components[name] = factory()
        return self._components[name]

    # ── Ingestion Tools ────────────────────────────────────────────────────

    def ingest_video(self, input_path: str) -> dict[str, Any]:
        """
        Load video files from a path (file or directory).

        Returns metadata for all loaded videos.
        """
        from src.ingestion.video_loader import VideoLoader

        loader = self._get_or_create("video_loader", VideoLoader)
        path = Path(input_path)

        if path.is_dir():
            metadata_list = loader.load_directory(path)
        elif path.is_file():
            metadata_list = [loader.load_single(path)]
        else:
            raise FileNotFoundError(f"Input path not found: {input_path}")

        return {
            "status": "success",
            "videos_loaded": len(metadata_list),
            "total_duration": sum(m.duration for m in metadata_list),
            "metadata": metadata_list,
        }

    def preprocess_videos(
        self, metadata_list: list, work_dir: str = "./temp"
    ) -> dict[str, Any]:
        """
        Preprocess all loaded videos (proxy generation, audio extraction,
        keyframe sampling).
        """
        from src.ingestion.preprocessor import Preprocessor

        preprocessor = self._get_or_create(
            "preprocessor", lambda: Preprocessor(work_dir),
        )
        results = preprocessor.preprocess_all(metadata_list)

        return {
            "status": "success",
            "cameras_processed": len(results),
            "preprocessed": results,
        }

    # ── Analysis Tools ─────────────────────────────────────────────────────

    def detect_scenes(self, preprocessed: dict) -> dict[str, Any]:
        """Run scene detection on all preprocessed videos."""
        from src.analysis.scene_detector import SceneDetector

        detector = self._get_or_create("scene_detector", SceneDetector)
        scenes = detector.detect_all(preprocessed)

        return {
            "status": "success",
            "scenes_detected": len(scenes),
            "scenes": scenes,
        }

    def analyze_audio(
        self, audio_path: str, scenes: list
    ) -> dict[str, Any]:
        """Run audio analysis (transcription, energy, vow detection)."""
        from src.analysis.audio_analyzer import AudioAnalyzer

        analyzer = self._get_or_create("audio_analyzer", AudioAnalyzer)
        analyses = analyzer.analyze_audio(audio_path, scenes)

        speech_scenes = sum(1 for a in analyses if a.has_speech)
        vow_scenes = sum(1 for a in analyses if a.vow_keywords_found)

        return {
            "status": "success",
            "scenes_analyzed": len(analyses),
            "speech_scenes": speech_scenes,
            "vow_scenes": vow_scenes,
            "analyses": analyses,
        }

    def analyze_visuals(self, scenes: list) -> dict[str, Any]:
        """Run visual analysis (faces, emotions, composition)."""
        from src.analysis.visual_analyzer import VisualAnalyzer

        analyzer = self._get_or_create("visual_analyzer", VisualAnalyzer)
        analyses = analyzer.analyze_scenes(scenes)

        faces_found = sum(a.face_count for a in analyses)

        return {
            "status": "success",
            "scenes_analyzed": len(analyses),
            "total_faces_detected": faces_found,
            "analyses": analyses,
        }

    def classify_scenes(
        self, scenes: list, visual_analyses: list, audio_analyses: list
    ) -> dict[str, Any]:
        """Classify scenes into wedding categories using AI."""
        from src.analysis.scene_classifier import SceneClassifier

        classifier = self._get_or_create("scene_classifier", SceneClassifier)
        classifications = classifier.classify_scenes(
            scenes, visual_analyses, audio_analyses,
        )

        return {
            "status": "success",
            "scenes_classified": len(classifications),
            "classifications": classifications,
        }

    # ── Narrative Tools ────────────────────────────────────────────────────

    def load_narrative_arc(
        self, arc_id: Optional[str] = None
    ) -> dict[str, Any]:
        """Load a narrative arc definition."""
        from src.narrative.arc_engine import NarrativeArcEngine

        engine = self._get_or_create("arc_engine", NarrativeArcEngine)
        arc = engine.get_arc(arc_id)

        return {
            "status": "success",
            "arc_id": arc.arc_id,
            "arc_name": arc.name,
            "phases": len(arc.phases),
            "arc": arc,
        }

    def map_scenes_to_phases(
        self, classifications: list, arc
    ) -> dict[str, Any]:
        """Map classified scenes to narrative arc phases."""
        from src.narrative.arc_engine import NarrativeArcEngine

        engine = self._get_or_create("arc_engine", NarrativeArcEngine)

        phase_map = {}
        for classification in classifications:
            phase = engine.map_scene_to_phase(classification, arc)
            phase_map[classification.scene_id] = phase

        assigned = sum(1 for p in phase_map.values() if p is not None)

        return {
            "status": "success",
            "total_scenes": len(classifications),
            "assigned_to_phase": assigned,
            "unassigned": len(classifications) - assigned,
            "phase_map": phase_map,
        }

    def rank_moments(
        self,
        scenes: list,
        visual_analyses: list,
        audio_analyses: list,
        classifications: list,
        arc,
        phase_map: dict,
    ) -> dict[str, Any]:
        """Score and rank all moments for highlight selection."""
        from src.narrative.moment_ranker import MomentRanker

        ranker = self._get_or_create("moment_ranker", MomentRanker)
        scores = ranker.rank_moments(
            scenes, visual_analyses, audio_analyses,
            classifications, arc, phase_map,
        )

        return {
            "status": "success",
            "moments_ranked": len(scores),
            "top_score": scores[0].total_score if scores else 0,
            "scores": scores,
        }

    def generate_edl(
        self, ranked_moments: list, arc
    ) -> dict[str, Any]:
        """Generate the edit decision list."""
        from src.narrative.edit_decision import EditDecisionGenerator

        generator = self._get_or_create("edl_generator", EditDecisionGenerator)
        edl = generator.generate(ranked_moments, arc)

        return {
            "status": "success",
            "clips_in_edl": len(edl.decisions),
            "total_duration": edl.actual_duration,
            "edl": edl,
        }

    # ── Rendering Tools ────────────────────────────────────────────────────

    def render_highlight(
        self,
        edl,
        output_path: Optional[str] = None,
        work_dir: str = "./temp",
    ) -> dict[str, Any]:
        """Render the final highlight film."""
        from src.assembly.renderer import Renderer

        renderer = self._get_or_create(
            "renderer", lambda: Renderer(work_dir),
        )
        result = renderer.render(edl, output_path)

        return {
            "status": "success",
            "output_path": str(result.output_path),
            "duration": result.duration,
            "render_time": result.render_time,
            "result": result,
        }

    def export_edl_json(
        self, edl, output_path: str = "./output/edl.json"
    ) -> dict[str, Any]:
        """Export the EDL as a JSON file."""
        from src.narrative.edit_decision import EditDecisionGenerator

        generator = self._get_or_create("edl_generator", EditDecisionGenerator)
        path = generator.export_edl_json(edl, output_path)

        return {
            "status": "success",
            "exported_to": str(path),
        }
