"""
Custom exceptions for the Narrative-Driven Auto-Editor.

Each pipeline stage has its own exception class so errors can be
caught and handled (or retried) at the appropriate level.
"""


class AutoEditorError(Exception):
    """Base exception for all auto-editor errors."""

    def __init__(self, message: str, stage: str = "unknown"):
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


class VideoLoadError(AutoEditorError):
    """Raised when a video file cannot be loaded or is invalid."""

    def __init__(self, message: str, file_path: str = ""):
        self.file_path = file_path
        super().__init__(f"{message} (file: {file_path})", stage="ingestion")


class PreprocessingError(AutoEditorError):
    """Raised during video preprocessing (proxy gen, frame extraction)."""

    def __init__(self, message: str):
        super().__init__(message, stage="preprocessing")


class SceneDetectionError(AutoEditorError):
    """Raised when scene detection fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="scene_detection")


class AudioAnalysisError(AutoEditorError):
    """Raised when audio analysis (transcription, energy) fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="audio_analysis")


class VisualAnalysisError(AutoEditorError):
    """Raised when visual analysis (faces, emotions) fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="visual_analysis")


class ClassificationError(AutoEditorError):
    """Raised when AI scene classification fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="classification")


class NarrativeError(AutoEditorError):
    """Raised when narrative arc processing fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="narrative")


class EditDecisionError(AutoEditorError):
    """Raised when EDL generation fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="edit_decision")


class RenderError(AutoEditorError):
    """Raised when final video rendering fails."""

    def __init__(self, message: str):
        super().__init__(message, stage="render")


class AgentError(AutoEditorError):
    """Raised when the agent orchestrator encounters an error."""

    def __init__(self, message: str):
        super().__init__(message, stage="agent")
