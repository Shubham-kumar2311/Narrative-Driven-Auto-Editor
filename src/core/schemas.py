"""
Pydantic data models for the entire pipeline.

Every data structure flowing through the system is defined here,
ensuring type safety and validation at every stage.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────────────


class SceneType(str, Enum):
    """Wedding scene categories the classifier can assign."""

    PREPARATION = "preparation"
    PROCESSIONAL = "processional"
    CEREMONY = "ceremony"
    VOWS = "vows"
    RING_EXCHANGE = "ring_exchange"
    FIRST_KISS = "first_kiss"
    RECESSIONAL = "recessional"
    FIRST_DANCE = "first_dance"
    SPEECHES = "speeches"
    CAKE_CUTTING = "cake_cutting"
    BOUQUET_TOSS = "bouquet_toss"
    RECEPTION = "reception"
    EMOTIONAL_REACTION = "emotional_reaction"
    CANDID = "candid"
    GROUP_PHOTO = "group_photo"
    UNKNOWN = "unknown"


class EmotionType(str, Enum):
    """Detectable emotions from face analysis."""

    HAPPY = "happy"
    SAD = "sad"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"
    ANGRY = "angry"
    FEAR = "fear"
    DISGUST = "disgust"


class TransitionType(str, Enum):
    """Available transition effects between clips."""

    CUT = "cut"
    CROSSFADE = "crossfade"
    FADE_TO_BLACK = "fade_to_black"
    FADE_FROM_BLACK = "fade_from_black"
    DISSOLVE = "dissolve"


class NarrativePhase(str, Enum):
    """Phases within a narrative arc."""

    ANTICIPATION = "anticipation"
    ARRIVAL = "arrival"
    SACRED_MOMENTS = "sacred_moments"
    THE_PROMISE = "the_promise"
    CELEBRATION = "celebration"
    FINALE = "finale"


# ── Video Metadata ─────────────────────────────────────────────────────────────


class VideoMetadata(BaseModel):
    """Metadata extracted from a source video file."""

    file_path: Path
    filename: str
    duration: float  # seconds
    fps: float
    width: int
    height: int
    codec: str = "unknown"
    file_size_mb: float = 0.0
    camera_id: str = "cam_01"  # for multi-angle support


# ── Scene & Segment Models ─────────────────────────────────────────────────────


class Scene(BaseModel):
    """A detected scene (shot) within the footage."""

    scene_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    source_file: str
    start_time: float  # seconds
    end_time: float  # seconds
    duration: float  # seconds
    start_frame: int = 0
    end_frame: int = 0
    thumbnail_path: Optional[str] = None
    camera_id: str = "cam_01"

    @property
    def midpoint(self) -> float:
        return (self.start_time + self.end_time) / 2


class AudioSegment(BaseModel):
    """A segment of analyzed audio."""

    start_time: float
    end_time: float
    duration: float
    segment_type: str  # speech, music, silence, crowd_noise
    transcript: Optional[str] = None
    confidence: float = 0.0
    energy_level: float = 0.0  # 0-1 normalized audio energy
    keywords_found: list[str] = Field(default_factory=list)


class FaceDetection(BaseModel):
    """A detected face within a frame."""

    timestamp: float
    bounding_box: dict  # {x, y, width, height}
    confidence: float = 0.0
    emotion: Optional[EmotionType] = None
    emotion_confidence: float = 0.0


# ── Analysis Results ───────────────────────────────────────────────────────────


class VisualAnalysis(BaseModel):
    """Visual analysis results for a scene."""

    scene_id: str
    face_count: int = 0
    faces: list[FaceDetection] = Field(default_factory=list)
    dominant_emotion: Optional[EmotionType] = None
    composition_score: float = 0.0  # 0-1 (rule of thirds, framing)
    brightness: float = 0.0  # 0-1 normalized
    blur_score: float = 0.0  # 0-1 (0=sharp, 1=very blurry)
    motion_intensity: float = 0.0  # 0-1


class AudioAnalysis(BaseModel):
    """Audio analysis results for a scene."""

    scene_id: str
    segments: list[AudioSegment] = Field(default_factory=list)
    has_speech: bool = False
    has_music: bool = False
    speech_ratio: float = 0.0  # fraction of scene that is speech
    avg_energy: float = 0.0
    peak_energy: float = 0.0
    transcript: str = ""
    vow_keywords_found: list[str] = Field(default_factory=list)


class SceneClassification(BaseModel):
    """AI classification result for a scene."""

    scene_id: str
    primary_type: SceneType = SceneType.UNKNOWN
    secondary_types: list[SceneType] = Field(default_factory=list)
    confidence: float = 0.0
    reasoning: str = ""


# ── Narrative Models ───────────────────────────────────────────────────────────


class PhaseDefinition(BaseModel):
    """Definition of a single phase within a narrative arc."""

    phase: NarrativePhase
    name: str
    target_duration: float  # seconds
    min_duration: float = 5.0
    max_duration: float = 60.0
    preferred_scene_types: list[SceneType] = Field(default_factory=list)
    emotion_target: str = "neutral"  # desired emotional tone
    transition_in: TransitionType = TransitionType.CUT
    transition_out: TransitionType = TransitionType.CROSSFADE


class NarrativeArc(BaseModel):
    """A complete narrative arc definition."""

    arc_id: str
    name: str
    description: str
    total_duration: float  # target total in seconds
    phases: list[PhaseDefinition] = Field(default_factory=list)


class MomentScore(BaseModel):
    """Scoring result for a potential highlight moment."""

    scene_id: str
    scene: Scene
    visual_score: float = 0.0  # 0-1
    audio_score: float = 0.0  # 0-1
    emotional_score: float = 0.0  # 0-1
    narrative_score: float = 0.0  # 0-1
    total_score: float = 0.0  # weighted combination
    assigned_phase: Optional[NarrativePhase] = None
    classification: Optional[SceneClassification] = None


# ── Edit Decision List ─────────────────────────────────────────────────────────


class EditDecision(BaseModel):
    """A single edit decision — one clip in the final film."""

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    scene_id: str
    source_file: str
    start_time: float
    end_time: float
    duration: float
    phase: NarrativePhase
    scene_type: SceneType
    camera_id: str = "cam_01"
    transition_in: TransitionType = TransitionType.CUT
    transition_out: TransitionType = TransitionType.CROSSFADE
    score: float = 0.0
    order: int = 0  # position in final sequence


class EditDecisionList(BaseModel):
    """The complete edit decision list for the highlight film."""

    edl_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    narrative_arc: str
    target_duration: float
    actual_duration: float = 0.0
    decisions: list[EditDecision] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)

    def total_duration(self) -> float:
        return sum(d.duration for d in self.decisions)


# ── Pipeline Output ────────────────────────────────────────────────────────────


class HighlightFilm(BaseModel):
    """Final output metadata for the rendered highlight film."""

    output_path: Path
    duration: float
    resolution: str
    format: str
    narrative_arc: str
    num_clips: int
    scenes_analyzed: int
    render_time: float = 0.0  # seconds to render
    created_at: datetime = Field(default_factory=datetime.now)


class PipelineState(BaseModel):
    """Tracks the state of the full processing pipeline."""

    video_metadata: list[VideoMetadata] = Field(default_factory=list)
    scenes: list[Scene] = Field(default_factory=list)
    visual_analyses: list[VisualAnalysis] = Field(default_factory=list)
    audio_analyses: list[AudioAnalysis] = Field(default_factory=list)
    classifications: list[SceneClassification] = Field(default_factory=list)
    moment_scores: list[MomentScore] = Field(default_factory=list)
    edl: Optional[EditDecisionList] = None
    highlight_film: Optional[HighlightFilm] = None
    current_stage: str = "initialized"
    errors: list[str] = Field(default_factory=list)
