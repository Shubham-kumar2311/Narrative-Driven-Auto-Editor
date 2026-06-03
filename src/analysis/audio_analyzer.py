"""
Audio analysis module.

Uses local OpenAI Whisper for speech transcription and librosa
for audio feature extraction. Detects speech segments, identifies
wedding vow keywords, and analyzes audio energy for emotional peaks.

All processing runs locally — no API calls required.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import get_settings
from src.core.exceptions import AudioAnalysisError
from src.core.logger import get_logger, log_progress
from src.core.schemas import AudioAnalysis, AudioSegment, Scene

logger = get_logger("audio_analyzer")


class AudioAnalyzer:
    """
    Analyzes audio tracks from wedding footage.

    Capabilities:
    - Transcribe speech using local Whisper model
    - Detect speech vs music vs silence segments
    - Find vow keywords ("I do", "take you", etc.)
    - Measure audio energy for emotional intensity
    - Detect musical beats for transition timing
    """

    def __init__(self):
        self.settings = get_settings()
        self._whisper_model = None

    @property
    def whisper_model(self):
        """Lazy-load the Whisper model on first use."""
        if self._whisper_model is None:
            try:
                import whisper

                model_name = self.settings.whisper_model_size
                logger.info(f"Loading Whisper model: {model_name} (this may take a moment)...")
                self._whisper_model = whisper.load_model(model_name)
                logger.info(f"  ✓ Whisper model '{model_name}' loaded")
            except ImportError:
                logger.warning("Whisper not installed — transcription will be unavailable")
                self._whisper_model = None
            except Exception as e:
                logger.warning(f"Failed to load Whisper: {e}")
                self._whisper_model = None

        return self._whisper_model

    def analyze_audio(
        self,
        audio_path: str | Path,
        scenes: list[Scene],
    ) -> list[AudioAnalysis]:
        """
        Run full audio analysis for each scene.

        Args:
            audio_path: Path to the extracted WAV file.
            scenes: List of detected scenes with timestamps.

        Returns:
            List of AudioAnalysis results, one per scene.
        """
        path = Path(audio_path)
        if not path.exists():
            raise AudioAnalysisError(f"Audio file not found: {path}")

        logger.info(f"Analyzing audio: {path.name} ({len(scenes)} scenes)")

        # Load audio with librosa
        audio_data, sr = self._load_audio(path)
        if audio_data is None:
            logger.warning("Failed to load audio — returning empty analyses")
            return [self._empty_analysis(s.scene_id) for s in scenes]

        # Transcribe the full audio
        full_transcript = self._transcribe_full(path)

        # Analyze each scene
        results = []
        for i, scene in enumerate(scenes):
            analysis = self._analyze_scene_audio(
                audio_data, sr, scene, full_transcript,
            )
            results.append(analysis)

            if (i + 1) % 20 == 0:
                log_progress(i + 1, len(scenes), "scenes analyzed (audio)")

        logger.info(f"  ✓ Audio analysis complete for {len(results)} scenes")
        return results

    def _load_audio(self, audio_path: Path) -> tuple:
        """Load audio file using librosa."""
        try:
            import librosa

            audio_data, sr = librosa.load(str(audio_path), sr=16000, mono=True)
            logger.info(f"  Audio loaded: {len(audio_data) / sr:.1f}s at {sr}Hz")
            return audio_data, sr
        except ImportError:
            logger.warning("librosa not installed — falling back to basic analysis")
            return None, 16000
        except Exception as e:
            logger.warning(f"Failed to load audio with librosa: {e}")
            return None, 16000

    def _transcribe_full(self, audio_path: Path) -> dict:
        """Transcribe the full audio track using Whisper."""
        if self.whisper_model is None:
            return {"segments": [], "text": ""}

        logger.info("  Transcribing audio with Whisper (this takes a while)...")

        try:
            result = self.whisper_model.transcribe(
                str(audio_path),
                language=None,  # auto-detect
                verbose=False,
            )
            num_segments = len(result.get("segments", []))
            logger.info(
                f"  ✓ Transcription complete: {num_segments} segments, "
                f"{len(result.get('text', ''))} characters"
            )
            return result
        except Exception as e:
            logger.warning(f"Transcription failed: {e}")
            return {"segments": [], "text": ""}

    def _analyze_scene_audio(
        self,
        audio_data: Optional[np.ndarray],
        sr: int,
        scene: Scene,
        full_transcript: dict,
    ) -> AudioAnalysis:
        """Analyze audio for a single scene."""
        scene_id = scene.scene_id

        # Extract transcript segments that overlap with this scene
        scene_segments = []
        scene_transcript_parts = []
        vow_keywords = []

        for seg in full_transcript.get("segments", []):
            seg_start = seg.get("start", 0)
            seg_end = seg.get("end", 0)

            # Check overlap with scene
            if seg_start < scene.end_time and seg_end > scene.start_time:
                text = seg.get("text", "").strip()
                if text:
                    scene_transcript_parts.append(text)

                    # Check for vow keywords
                    text_lower = text.lower()
                    for keyword in self.settings.vow_keywords:
                        if keyword in text_lower and keyword not in vow_keywords:
                            vow_keywords.append(keyword)

                    scene_segments.append(AudioSegment(
                        start_time=max(seg_start, scene.start_time),
                        end_time=min(seg_end, scene.end_time),
                        duration=min(seg_end, scene.end_time) - max(seg_start, scene.start_time),
                        segment_type="speech",
                        transcript=text,
                        confidence=seg.get("avg_logprob", 0),
                        keywords_found=[k for k in self.settings.vow_keywords if k in text_lower],
                    ))

        full_scene_text = " ".join(scene_transcript_parts)

        # Calculate audio energy for this scene's time range
        avg_energy = 0.0
        peak_energy = 0.0
        has_speech = len(scene_segments) > 0
        speech_ratio = 0.0

        if audio_data is not None:
            start_sample = int(scene.start_time * sr)
            end_sample = int(scene.end_time * sr)
            end_sample = min(end_sample, len(audio_data))

            if start_sample < end_sample:
                scene_audio = audio_data[start_sample:end_sample]
                avg_energy = float(np.sqrt(np.mean(scene_audio ** 2)))
                peak_energy = float(np.max(np.abs(scene_audio)))

                # Estimate speech ratio
                speech_duration = sum(s.duration for s in scene_segments)
                speech_ratio = min(speech_duration / scene.duration, 1.0) if scene.duration > 0 else 0.0

                # Detect if there's music (higher energy without speech)
                has_music = avg_energy > 0.01 and speech_ratio < 0.3

        return AudioAnalysis(
            scene_id=scene_id,
            segments=scene_segments,
            has_speech=has_speech,
            has_music=avg_energy > 0.01 and not has_speech,
            speech_ratio=speech_ratio,
            avg_energy=avg_energy,
            peak_energy=peak_energy,
            transcript=full_scene_text,
            vow_keywords_found=vow_keywords,
        )

    def _empty_analysis(self, scene_id: str) -> AudioAnalysis:
        """Return an empty analysis when audio processing fails."""
        return AudioAnalysis(scene_id=scene_id)

    def get_beat_timestamps(self, audio_path: str | Path) -> list[float]:
        """
        Detect musical beat timestamps for transition timing.

        Returns a list of timestamps (in seconds) where beats occur.
        Useful for aligning cuts to the music.
        """
        try:
            import librosa

            audio_data, sr = librosa.load(str(audio_path), sr=22050)
            tempo, beat_frames = librosa.beat.beat_track(y=audio_data, sr=sr)
            beat_times = librosa.frames_to_time(beat_frames, sr=sr)

            logger.info(
                f"  Detected {len(beat_times)} beats at ~{float(tempo):.0f} BPM"
            )
            return beat_times.tolist()

        except ImportError:
            logger.warning("librosa not installed — beat detection unavailable")
            return []
        except Exception as e:
            logger.warning(f"Beat detection failed: {e}")
            return []
