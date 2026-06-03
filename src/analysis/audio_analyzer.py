"""
Audio analysis module.

Uses the Groq API (free tier) to run Whisper transcription
on extracted audio. Detects speech segments, identifies wedding
vow keywords, and analyzes audio energy for emotional peaks.

No local models — all AI runs through free cloud APIs.
"""

import os
import math
import struct
import wave
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from src.core.exceptions import AudioAnalysisError
from src.core.logger import get_logger, log_progress
from src.core.schemas import AudioAnalysis, AudioSegment, Scene

logger = get_logger("audio_analyzer")

# Max file size for Groq Whisper API (25 MB)
MAX_AUDIO_SIZE_MB = 25


class AudioAnalyzer:
    """
    Analyzes audio tracks from wedding footage.

    Uses the Groq API (free tier) for Whisper transcription.
    Audio energy is computed locally using raw WAV math (no ML).

    Capabilities:
    - Transcribe speech using Groq Whisper API (cloud)
    - Find vow keywords ("I do", "take you", etc.)
    - Measure audio energy for emotional intensity (basic math)
    """

    def __init__(self):
        self.settings = get_settings()
        self._groq_client = None

    @property
    def groq_client(self):
        """Lazy-load the Groq API client."""
        if self._groq_client is None:
            api_key = self.settings.groq_api_key
            if not api_key:
                logger.warning(
                    "GROQ_API_KEY not set — transcription will be unavailable. "
                    "Get a free key at https://console.groq.com/keys"
                )
                return None

            try:
                from groq import Groq

                self._groq_client = Groq(api_key=api_key)
                logger.info("  ✓ Groq API client initialized")
            except ImportError:
                logger.warning("groq package not installed — run: pip install groq")
                return None
            except Exception as e:
                logger.warning(f"Failed to initialize Groq client: {e}")
                return None

        return self._groq_client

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

        # Read raw audio data for energy calculations
        audio_samples, sample_rate = self._read_wav_samples(path)

        # Transcribe the full audio via Groq Whisper API
        full_transcript = self._transcribe_with_groq(path)

        # Analyze each scene
        results = []
        for i, scene in enumerate(scenes):
            analysis = self._analyze_scene_audio(
                audio_samples, sample_rate, scene, full_transcript,
            )
            results.append(analysis)

            if (i + 1) % 20 == 0:
                log_progress(i + 1, len(scenes), "scenes analyzed (audio)")

        logger.info(f"  ✓ Audio analysis complete for {len(results)} scenes")
        return results

    def _read_wav_samples(self, audio_path: Path) -> tuple[list[float], int]:
        """
        Read WAV file samples using the stdlib wave module.
        No external dependencies — just raw PCM parsing.

        Returns:
            Tuple of (normalized_samples, sample_rate).
        """
        try:
            with wave.open(str(audio_path), "rb") as wf:
                n_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()

                raw_data = wf.readframes(n_frames)

            # Parse PCM samples
            if sample_width == 2:  # 16-bit audio
                fmt = f"<{n_frames * n_channels}h"
                samples = struct.unpack(fmt, raw_data)
            elif sample_width == 1:  # 8-bit audio
                samples = [s - 128 for s in raw_data]
            else:
                logger.warning(f"Unsupported sample width: {sample_width}")
                return [], sample_rate

            # If stereo, take first channel only
            if n_channels > 1:
                samples = samples[::n_channels]

            # Normalize to -1.0 to 1.0
            max_val = 2 ** (sample_width * 8 - 1)
            normalized = [s / max_val for s in samples]

            logger.info(
                f"  Audio loaded: {len(normalized) / sample_rate:.1f}s at {sample_rate}Hz"
            )
            return normalized, sample_rate

        except Exception as e:
            logger.warning(f"Failed to read WAV file: {e}")
            return [], 16000

    def _transcribe_with_groq(self, audio_path: Path) -> dict:
        """
        Transcribe audio using Groq's free Whisper API.

        Groq provides Whisper-large-v3 for free with generous rate limits.
        """
        client = self.groq_client
        if client is None:
            return {"segments": [], "text": ""}

        # Check file size — Groq has a 25MB limit
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        if file_size_mb > MAX_AUDIO_SIZE_MB:
            logger.info(
                f"  Audio file too large ({file_size_mb:.1f}MB > {MAX_AUDIO_SIZE_MB}MB). "
                "Splitting into chunks..."
            )
            return self._transcribe_chunked(audio_path)

        logger.info("  Transcribing audio via Groq Whisper API...")

        try:
            with open(audio_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=(audio_path.name, audio_file.read()),
                    model="whisper-large-v3",
                    response_format="verbose_json",
                    language="en",
                )

            # Parse the response
            segments = []
            if hasattr(transcription, "segments") and transcription.segments:
                for seg in transcription.segments:
                    segments.append({
                        "start": seg.get("start", seg.start) if isinstance(seg, dict) else seg.start,
                        "end": seg.get("end", seg.end) if isinstance(seg, dict) else seg.end,
                        "text": seg.get("text", seg.text) if isinstance(seg, dict) else seg.text,
                    })

            full_text = transcription.text if hasattr(transcription, "text") else ""

            logger.info(
                f"  ✓ Transcription complete: {len(segments)} segments, "
                f"{len(full_text)} characters"
            )

            return {"segments": segments, "text": full_text}

        except Exception as e:
            logger.warning(f"Groq transcription failed: {e}")
            return {"segments": [], "text": ""}

    def _transcribe_chunked(self, audio_path: Path) -> dict:
        """
        Split large audio files into chunks and transcribe each.
        Groq Whisper API has a 25MB file size limit.
        """
        import subprocess

        chunk_dir = audio_path.parent / "audio_chunks"
        chunk_dir.mkdir(exist_ok=True)

        # Split into 5-minute chunks using FFmpeg
        chunk_duration = 300  # 5 minutes
        ffmpeg = self.settings.ffmpeg_path

        # Get total duration
        try:
            probe_cmd = [
                self.settings.ffprobe_path, "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0", str(audio_path),
            ]
            result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=10)
            total_duration = float(result.stdout.strip())
        except Exception:
            total_duration = 3600  # assume 1 hour

        all_segments = []
        full_text_parts = []
        num_chunks = math.ceil(total_duration / chunk_duration)

        for i in range(num_chunks):
            start = i * chunk_duration
            chunk_path = chunk_dir / f"chunk_{i:03d}.wav"

            # Extract chunk with FFmpeg
            cmd = [
                ffmpeg, "-y",
                "-i", str(audio_path),
                "-ss", str(start),
                "-t", str(chunk_duration),
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                str(chunk_path),
            ]

            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
            except subprocess.CalledProcessError:
                continue

            if not chunk_path.exists():
                continue

            # Transcribe this chunk
            client = self.groq_client
            if client is None:
                break

            try:
                with open(chunk_path, "rb") as f:
                    transcription = client.audio.transcriptions.create(
                        file=(chunk_path.name, f.read()),
                        model="whisper-large-v3",
                        response_format="verbose_json",
                        language="en",
                    )

                if hasattr(transcription, "segments") and transcription.segments:
                    for seg in transcription.segments:
                        seg_data = seg if isinstance(seg, dict) else {
                            "start": seg.start, "end": seg.end, "text": seg.text
                        }
                        # Offset timestamps by chunk start time
                        seg_data["start"] = seg_data["start"] + start
                        seg_data["end"] = seg_data["end"] + start
                        all_segments.append(seg_data)

                if hasattr(transcription, "text"):
                    full_text_parts.append(transcription.text)

                logger.info(f"  Chunk {i + 1}/{num_chunks} transcribed")

            except Exception as e:
                logger.warning(f"  Chunk {i + 1} transcription failed: {e}")

            # Clean up chunk
            chunk_path.unlink(missing_ok=True)

        return {
            "segments": all_segments,
            "text": " ".join(full_text_parts),
        }

    def _analyze_scene_audio(
        self,
        audio_samples: list[float],
        sample_rate: int,
        scene: Scene,
        full_transcript: dict,
    ) -> AudioAnalysis:
        """Analyze audio for a single scene."""
        scene_id = scene.scene_id

        # Extract transcript segments overlapping this scene
        scene_segments = []
        scene_transcript_parts = []
        vow_keywords = []

        for seg in full_transcript.get("segments", []):
            seg_start = seg.get("start", 0)
            seg_end = seg.get("end", 0)

            # Check overlap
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
                        confidence=0.9,
                        keywords_found=[
                            k for k in self.settings.vow_keywords if k in text_lower
                        ],
                    ))

        full_scene_text = " ".join(scene_transcript_parts)

        # Compute audio energy from raw samples (no ML needed)
        avg_energy = 0.0
        peak_energy = 0.0
        has_speech = len(scene_segments) > 0
        speech_ratio = 0.0

        if audio_samples and sample_rate > 0:
            start_idx = int(scene.start_time * sample_rate)
            end_idx = int(scene.end_time * sample_rate)
            end_idx = min(end_idx, len(audio_samples))

            if start_idx < end_idx:
                scene_audio = audio_samples[start_idx:end_idx]

                # RMS energy
                sum_sq = sum(s * s for s in scene_audio)
                avg_energy = math.sqrt(sum_sq / len(scene_audio))

                # Peak
                peak_energy = max(abs(s) for s in scene_audio)

                # Speech ratio
                speech_duration = sum(s.duration for s in scene_segments)
                speech_ratio = (
                    min(speech_duration / scene.duration, 1.0)
                    if scene.duration > 0 else 0.0
                )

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
