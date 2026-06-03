"""
AI-powered scene classification module.

Combines audio cues, heuristic rules, and Google Gemini (free tier)
to classify each scene into wedding categories (vows, first dance, etc.).

No local ML models are used.
"""

import base64
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.settings import get_settings
from src.core.logger import get_logger
from src.core.schemas import (
    AudioAnalysis,
    Scene,
    SceneClassification,
    SceneType,
    VisualAnalysis,
)

logger = get_logger("scene_classifier")


class SceneClassifier:
    """
    Classifies scenes into wedding categories using AI.

    Combines signal sources:
    1. Audio transcript analysis (keyword matching)
    2. Heuristic rules (faces, emotions, motion)
    3. Google Gemini reasoning (cloud API)
    """

    def __init__(self):
        self.settings = get_settings()
        self._gemini_model = None

    @property
    def gemini_client(self):
        """Lazy-load Gemini API client."""
        if self._gemini_model is None:
            api_key = self.settings.gemini_api_key
            if not api_key:
                logger.warning(
                    "GEMINI_API_KEY not set. Classification will rely purely on "
                    "audio and heuristics. Get a free key at https://aistudio.google.com/apikey"
                )
                return None

            try:
                import google.generativeai as genai

                genai.configure(api_key=api_key)
                self._gemini_model = genai.GenerativeModel("gemini-1.5-flash")
            except ImportError:
                return None
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
                return None

        return self._gemini_model

    def classify_scenes(
        self,
        scenes: list[Scene],
        visual_analyses: list[VisualAnalysis],
        audio_analyses: list[AudioAnalysis],
    ) -> list[SceneClassification]:
        """
        Classify all scenes into wedding categories.
        """
        logger.info(f"Classifying {len(scenes)} scenes...")

        visual_map = {v.scene_id: v for v in visual_analyses}
        audio_map = {a.scene_id: a for a in audio_analyses}

        classifications = []

        for i, scene in enumerate(scenes):
            visual = visual_map.get(scene.scene_id)
            audio = audio_map.get(scene.scene_id)

            classification = self._classify_single(scene, visual, audio)
            classifications.append(classification)

            if (i + 1) % 10 == 0:
                logger.debug(f"  Classified {i + 1}/{len(scenes)} scenes")

        type_counts = {}
        for c in classifications:
            t = c.primary_type.value
            type_counts[t] = type_counts.get(t, 0) + 1

        logger.info("  Classification summary:")
        for scene_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            logger.info(f"    {scene_type}: {count} scenes")

        return classifications

    def _classify_single(
        self,
        scene: Scene,
        visual: Optional[VisualAnalysis],
        audio: Optional[AudioAnalysis],
    ) -> SceneClassification:
        """Classify a single scene using all available signals."""
        scores = {st: 0.0 for st in SceneType}

        # 1) Audio-based classification
        if audio:
            audio_scores = self._classify_from_audio(audio)
            for st, score in audio_scores.items():
                scores[st] += score * 0.4  # 40% weight

        # 2) Heuristic rules (faces, emotions, etc.)
        rule_scores = self._classify_from_rules(scene, visual, audio)
        for st, score in rule_scores.items():
            scores[st] += score * 0.2  # 20% weight

        # 3) Gemini vision classification
        gemini_scores = self._classify_with_gemini(scene, visual, audio)
        if gemini_scores:
            for st, score in gemini_scores.items():
                scores[st] += score * 0.4  # 40% weight

        # Find best classification
        sorted_types = sorted(scores.items(), key=lambda x: -x[1])
        primary = sorted_types[0]
        secondary = [st for st, score in sorted_types[1:4] if score > 0.1]

        return SceneClassification(
            scene_id=scene.scene_id,
            primary_type=primary[0],
            secondary_types=secondary,
            confidence=min(primary[1] / 0.8, 1.0),  # normalize rough score
            reasoning=self._generate_reasoning(scene, visual, audio, primary[0]),
        )

    def _classify_from_audio(self, audio: AudioAnalysis) -> dict[SceneType, float]:
        """Classify based on audio transcript and characteristics."""
        scores = {st: 0.0 for st in SceneType}

        if audio.vow_keywords_found:
            keyword_count = len(audio.vow_keywords_found)
            scores[SceneType.VOWS] += min(keyword_count * 0.3, 1.0)
            scores[SceneType.CEREMONY] += 0.3

        if audio.has_speech and audio.avg_energy > 0.05:
            scores[SceneType.SPEECHES] += 0.4

        if audio.has_music and not audio.has_speech:
            scores[SceneType.FIRST_DANCE] += 0.3
            scores[SceneType.RECEPTION] += 0.3

        transcript = audio.transcript.lower()
        speech_keywords = {
            SceneType.SPEECHES: ["best man", "maid of honor", "toast", "raise your glass", "cheers"],
            SceneType.VOWS: ["i promise", "i vow", "forever", "i do", "take you"],
            SceneType.CEREMONY: ["dearly beloved", "gathered here", "holy matrimony", "pronounce"],
            SceneType.FIRST_DANCE: ["first dance", "our song"],
        }

        for scene_type, keywords in speech_keywords.items():
            for kw in keywords:
                if kw in transcript:
                    scores[scene_type] += 0.3

        return scores

    def _classify_from_rules(
        self,
        scene: Scene,
        visual: Optional[VisualAnalysis],
        audio: Optional[AudioAnalysis],
    ) -> dict[SceneType, float]:
        """Rule-based classification using heuristics."""
        scores = {st: 0.0 for st in SceneType}

        if visual:
            if visual.face_count == 0:
                scores[SceneType.CANDID] += 0.2
            elif visual.face_count == 2:
                scores[SceneType.VOWS] += 0.1
                scores[SceneType.FIRST_KISS] += 0.1
                scores[SceneType.FIRST_DANCE] += 0.1
            elif visual.face_count >= 5:
                scores[SceneType.GROUP_PHOTO] += 0.3
                scores[SceneType.RECEPTION] += 0.2

            if visual.dominant_emotion:
                from src.core.schemas import EmotionType
                if visual.dominant_emotion == EmotionType.HAPPY:
                    scores[SceneType.CELEBRATION] += 0.2
                    scores[SceneType.RECEPTION] += 0.1
                elif visual.dominant_emotion == EmotionType.SAD:
                    scores[SceneType.EMOTIONAL_REACTION] += 0.3
                    scores[SceneType.VOWS] += 0.1
                elif visual.dominant_emotion == EmotionType.SURPRISE:
                    scores[SceneType.EMOTIONAL_REACTION] += 0.2
                    scores[SceneType.BOUQUET_TOSS] += 0.1

            if visual.motion_intensity > 0.5:
                scores[SceneType.FIRST_DANCE] += 0.2
                scores[SceneType.RECEPTION] += 0.2
                scores[SceneType.BOUQUET_TOSS] += 0.1

        if audio:
            if audio.has_speech and audio.speech_ratio > 0.7:
                scores[SceneType.VOWS] += 0.2
                scores[SceneType.SPEECHES] += 0.2

        return scores

    def _classify_with_gemini(
        self,
        scene: Scene,
        visual: Optional[VisualAnalysis],
        audio: Optional[AudioAnalysis],
    ) -> Optional[dict[SceneType, float]]:
        """Use Google Gemini for visual scene classification."""
        model = self.gemini_client
        if model is None:
            return None

        try:
            frame = self._get_scene_frame(scene)
            if frame is None:
                return None

            # Resize to save bandwidth
            h, w = frame.shape[:2]
            max_dim = 800
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            image_bytes = base64.b64encode(buffer).decode('utf-8')

            prompt = """
            Classify this wedding video scene based on the image.
            Available categories: preparation, processional, ceremony, vows, ring_exchange,
            first_kiss, recessional, first_dance, speeches, cake_cutting, bouquet_toss,
            reception, emotional_reaction, candid, group_photo.

            Respond ONLY with JSON format:
            {"primary": "category_name", "confidence": 0.9, "secondary": ["cat1", "cat2"]}
            """

            content_parts = [
                prompt,
                {"mime_type": "image/jpeg", "data": image_bytes},
            ]

            response = model.generate_content(content_parts)
            return self._parse_gemini_response(response.text)

        except Exception as e:
            logger.debug(f"Gemini classification failed: {e}")
            return None

    def _parse_gemini_response(self, text: str) -> Optional[dict[SceneType, float]]:
        """Parse Gemini's JSON response."""
        try:
            import re
            json_match = re.search(r'\{[^}]+\}', text)
            if not json_match:
                return None

            data = json.loads(json_match.group())
            primary = data.get("primary", "unknown")
            confidence = float(data.get("confidence", 0.5))

            scores = {st: 0.0 for st in SceneType}

            try:
                primary_type = SceneType(primary)
                scores[primary_type] = confidence
            except ValueError:
                pass

            for sec in data.get("secondary", []):
                try:
                    sec_type = SceneType(sec)
                    scores[sec_type] = confidence * 0.5
                except ValueError:
                    pass

            return scores

        except (json.JSONDecodeError, ValueError):
            return None

    def _get_scene_frame(self, scene: Scene) -> Optional[np.ndarray]:
        """Extract a frame from the middle of the scene."""
        try:
            cap = cv2.VideoCapture(str(scene.source_file))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            mid_frame = int(scene.midpoint * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
            ret, frame = cap.read()
            cap.release()
            return frame if ret else None
        except Exception:
            return None

    def _generate_reasoning(
        self,
        scene: Scene,
        visual: Optional[VisualAnalysis],
        audio: Optional[AudioAnalysis],
        predicted_type: SceneType,
    ) -> str:
        """Generate a human-readable reasoning string."""
        reasons = []

        if audio and audio.vow_keywords_found:
            reasons.append(f"vow keywords: {audio.vow_keywords_found}")
        if audio and audio.has_speech:
            reasons.append("speech present")
        if visual and visual.face_count > 0:
            reasons.append(f"{visual.face_count} face(s)")
        if visual and visual.dominant_emotion:
            reasons.append(f"emotion: {visual.dominant_emotion.value}")

        if not reasons:
            reasons.append("visual classification")

        return f"Classified as {predicted_type.value}: " + "; ".join(reasons)
