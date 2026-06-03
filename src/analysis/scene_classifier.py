"""
AI-powered scene classification module.

Combines visual, audio, and temporal cues to classify each scene
into wedding categories (vows, first dance, speeches, etc.).

Uses a two-tier approach:
1. CLIP (local) for fast visual classification
2. Google Gemini (free tier) for nuanced multi-modal reasoning

Falls back gracefully if either is unavailable.
"""

import base64
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.settings import get_settings
from src.core.exceptions import ClassificationError
from src.core.logger import get_logger
from src.core.schemas import (
    AudioAnalysis,
    Scene,
    SceneClassification,
    SceneType,
    VisualAnalysis,
)

logger = get_logger("scene_classifier")

# CLIP text prompts for wedding scene classification
CLIP_PROMPTS = {
    SceneType.PREPARATION: [
        "a bride getting ready with makeup",
        "putting on a wedding dress",
        "groom adjusting tie or suit",
        "bridesmaids helping with hair",
    ],
    SceneType.PROCESSIONAL: [
        "bride walking down the aisle",
        "wedding processional",
        "father walking daughter down the aisle",
    ],
    SceneType.CEREMONY: [
        "wedding ceremony at altar",
        "priest or officiant at wedding",
        "couple standing at wedding altar",
    ],
    SceneType.VOWS: [
        "couple exchanging wedding vows",
        "bride or groom reading vows",
        "emotional moment during wedding vows",
    ],
    SceneType.RING_EXCHANGE: [
        "exchanging wedding rings",
        "putting ring on finger",
    ],
    SceneType.FIRST_KISS: [
        "wedding first kiss",
        "bride and groom kissing at altar",
    ],
    SceneType.RECESSIONAL: [
        "couple walking back down the aisle after wedding",
        "wedding recessional with guests cheering",
    ],
    SceneType.FIRST_DANCE: [
        "couple dancing their first dance at wedding",
        "slow dance at wedding reception",
    ],
    SceneType.SPEECHES: [
        "best man giving a speech at wedding",
        "wedding toast with microphone",
        "maid of honor speech",
    ],
    SceneType.CAKE_CUTTING: [
        "cutting the wedding cake together",
        "wedding cake cutting ceremony",
    ],
    SceneType.BOUQUET_TOSS: [
        "bride throwing the bouquet",
        "bridesmaids catching wedding bouquet",
    ],
    SceneType.RECEPTION: [
        "wedding reception party",
        "guests dancing at wedding",
        "wedding dinner table",
    ],
    SceneType.EMOTIONAL_REACTION: [
        "happy tears at wedding",
        "emotional reaction crying with joy",
        "guests wiping tears at ceremony",
    ],
    SceneType.CANDID: [
        "candid moment at wedding",
        "natural laughing at wedding",
        "couple sharing a quiet moment",
    ],
    SceneType.GROUP_PHOTO: [
        "wedding group photo",
        "family portrait at wedding",
    ],
}


class SceneClassifier:
    """
    Classifies scenes into wedding categories using AI.

    Combines three signal sources:
    1. CLIP visual embeddings (local, fast)
    2. Audio transcript analysis (keyword matching)
    3. Google Gemini reasoning (free tier, optional)
    """

    def __init__(self):
        self.settings = get_settings()
        self._clip_model = None
        self._clip_tokenizer = None
        self._clip_preprocess = None
        self._gemini_model = None

    def classify_scenes(
        self,
        scenes: list[Scene],
        visual_analyses: list[VisualAnalysis],
        audio_analyses: list[AudioAnalysis],
    ) -> list[SceneClassification]:
        """
        Classify all scenes into wedding categories.

        Args:
            scenes: Detected scenes.
            visual_analyses: Visual analysis results per scene.
            audio_analyses: Audio analysis results per scene.

        Returns:
            List of classifications with types and confidence scores.
        """
        logger.info(f"Classifying {len(scenes)} scenes...")

        # Build lookup maps
        visual_map = {v.scene_id: v for v in visual_analyses}
        audio_map = {a.scene_id: a for a in audio_analyses}

        classifications = []

        for i, scene in enumerate(scenes):
            visual = visual_map.get(scene.scene_id)
            audio = audio_map.get(scene.scene_id)

            classification = self._classify_single(scene, visual, audio)
            classifications.append(classification)

        # Log classification summary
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

        # 1) Audio-based classification (fast, reliable for speech scenes)
        if audio:
            audio_scores = self._classify_from_audio(audio)
            for st, score in audio_scores.items():
                scores[st] += score * 0.4  # 40% weight

        # 2) CLIP-based visual classification (local)
        clip_scores = self._classify_with_clip(scene)
        if clip_scores:
            for st, score in clip_scores.items():
                scores[st] += score * 0.35  # 35% weight

        # 3) Heuristic rules (temporal position, face count, etc.)
        rule_scores = self._classify_from_rules(scene, visual, audio)
        for st, score in rule_scores.items():
            scores[st] += score * 0.25  # 25% weight

        # Find the best classification
        sorted_types = sorted(scores.items(), key=lambda x: -x[1])
        primary = sorted_types[0]
        secondary = [st for st, score in sorted_types[1:4] if score > 0.1]

        return SceneClassification(
            scene_id=scene.scene_id,
            primary_type=primary[0],
            secondary_types=secondary,
            confidence=min(primary[1], 1.0),
            reasoning=self._generate_reasoning(scene, visual, audio, primary[0]),
        )

    def _classify_from_audio(self, audio: AudioAnalysis) -> dict[SceneType, float]:
        """Classify based on audio transcript and characteristics."""
        scores = {st: 0.0 for st in SceneType}

        # Vow keywords are strong signals
        if audio.vow_keywords_found:
            keyword_count = len(audio.vow_keywords_found)
            scores[SceneType.VOWS] += min(keyword_count * 0.3, 1.0)
            scores[SceneType.CEREMONY] += 0.3

        # Speech with high energy might be speeches/toasts
        if audio.has_speech and audio.avg_energy > 0.05:
            scores[SceneType.SPEECHES] += 0.4

        # Music without speech suggests dancing/reception
        if audio.has_music and not audio.has_speech:
            scores[SceneType.FIRST_DANCE] += 0.3
            scores[SceneType.RECEPTION] += 0.3

        # Check transcript for specific keywords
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

    def _classify_with_clip(self, scene: Scene) -> Optional[dict[SceneType, float]]:
        """Classify using OpenCLIP for visual similarity matching."""
        try:
            if self._clip_model is None:
                self._load_clip()

            if self._clip_model is None:
                return None

            import torch
            from PIL import Image

            # Extract a frame from the middle of the scene
            frame = self._get_scene_frame(scene)
            if frame is None:
                return None

            # Convert BGR to RGB PIL image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)

            # Encode image
            image_input = self._clip_preprocess(pil_image).unsqueeze(0)

            with torch.no_grad():
                image_features = self._clip_model.encode_image(image_input)
                image_features /= image_features.norm(dim=-1, keepdim=True)

            # Score against each scene type's prompts
            scores = {}
            for scene_type, prompts in CLIP_PROMPTS.items():
                text_tokens = self._clip_tokenizer(prompts)

                with torch.no_grad():
                    text_features = self._clip_model.encode_text(text_tokens)
                    text_features /= text_features.norm(dim=-1, keepdim=True)

                # Cosine similarity
                similarity = (image_features @ text_features.T).squeeze(0)
                scores[scene_type] = float(similarity.max())

            # Normalize scores to 0-1
            if scores:
                max_score = max(scores.values())
                min_score = min(scores.values())
                score_range = max_score - min_score if max_score != min_score else 1.0

                scores = {
                    st: (s - min_score) / score_range
                    for st, s in scores.items()
                }

            return scores

        except Exception as e:
            logger.debug(f"CLIP classification failed: {e}")
            return None

    def _load_clip(self):
        """Load the OpenCLIP model."""
        try:
            import open_clip

            model_name = "ViT-B-32"
            pretrained = "laion2b_s34b_b79k"

            logger.info(f"Loading CLIP model: {model_name}...")
            self._clip_model, _, self._clip_preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained,
            )
            self._clip_tokenizer = open_clip.get_tokenizer(model_name)
            self._clip_model.eval()
            logger.info("  ✓ CLIP model loaded")

        except ImportError:
            logger.warning("open-clip-torch not installed — CLIP classification disabled")
            self._clip_model = None
        except Exception as e:
            logger.warning(f"Failed to load CLIP: {e}")
            self._clip_model = None

    def _classify_from_rules(
        self,
        scene: Scene,
        visual: Optional[VisualAnalysis],
        audio: Optional[AudioAnalysis],
    ) -> dict[SceneType, float]:
        """Rule-based classification using heuristics."""
        scores = {st: 0.0 for st in SceneType}

        # Face count heuristics
        if visual:
            if visual.face_count == 0:
                scores[SceneType.CANDID] += 0.2
            elif visual.face_count == 2:
                # Two faces likely couple
                scores[SceneType.VOWS] += 0.1
                scores[SceneType.FIRST_KISS] += 0.1
                scores[SceneType.FIRST_DANCE] += 0.1
            elif visual.face_count >= 5:
                scores[SceneType.GROUP_PHOTO] += 0.3
                scores[SceneType.RECEPTION] += 0.2

            # Emotion-based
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

            # High motion suggests dancing or activity
            if visual.motion_intensity > 0.5:
                scores[SceneType.FIRST_DANCE] += 0.2
                scores[SceneType.RECEPTION] += 0.2
                scores[SceneType.BOUQUET_TOSS] += 0.1

        # Audio-based rules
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
        """
        Use Google Gemini (free tier) for nuanced classification.

        Only called for ambiguous scenes where CLIP + rules aren't confident.
        """
        if not self.settings.gemini_api_key:
            return None

        try:
            import google.generativeai as genai

            if self._gemini_model is None:
                genai.configure(api_key=self.settings.gemini_api_key)
                self._gemini_model = genai.GenerativeModel("gemini-1.5-flash")
                logger.info("  Gemini model initialized")

            # Build context for the LLM
            context = self._build_gemini_prompt(scene, visual, audio)

            # Get frame as image for the model
            frame = self._get_scene_frame(scene)
            content_parts = [context]

            if frame is not None:
                _, buffer = cv2.imencode('.jpg', frame)
                image_bytes = base64.b64encode(buffer).decode('utf-8')
                content_parts.append({
                    "mime_type": "image/jpeg",
                    "data": image_bytes,
                })

            response = self._gemini_model.generate_content(content_parts)
            result_text = response.text

            # Parse the response
            return self._parse_gemini_response(result_text)

        except Exception as e:
            logger.debug(f"Gemini classification failed: {e}")
            return None

    def _build_gemini_prompt(
        self,
        scene: Scene,
        visual: Optional[VisualAnalysis],
        audio: Optional[AudioAnalysis],
    ) -> str:
        """Build a prompt for Gemini scene classification."""
        prompt = """Classify this wedding video scene. Analyze the image and context below.

Available categories: preparation, processional, ceremony, vows, ring_exchange,
first_kiss, recessional, first_dance, speeches, cake_cutting, bouquet_toss,
reception, emotional_reaction, candid, group_photo

Context:
"""
        prompt += f"- Scene duration: {scene.duration:.1f}s\n"

        if visual:
            prompt += f"- Faces detected: {visual.face_count}\n"
            if visual.dominant_emotion:
                prompt += f"- Dominant emotion: {visual.dominant_emotion.value}\n"
            prompt += f"- Motion level: {visual.motion_intensity:.2f}\n"

        if audio:
            prompt += f"- Has speech: {audio.has_speech}\n"
            prompt += f"- Has music: {audio.has_music}\n"
            if audio.transcript:
                prompt += f"- Transcript: \"{audio.transcript[:200]}\"\n"
            if audio.vow_keywords_found:
                prompt += f"- Vow keywords found: {audio.vow_keywords_found}\n"

        prompt += """
Respond with JSON only:
{"primary": "category_name", "confidence": 0.0-1.0, "secondary": ["cat1", "cat2"]}"""

        return prompt

    def _parse_gemini_response(self, text: str) -> Optional[dict[SceneType, float]]:
        """Parse Gemini's JSON response into scene type scores."""
        try:
            # Try to extract JSON from the response
            import re
            json_match = re.search(r'\{[^}]+\}', text)
            if not json_match:
                return None

            data = json.loads(json_match.group())
            primary = data.get("primary", "unknown")
            confidence = float(data.get("confidence", 0.5))

            scores = {st: 0.0 for st in SceneType}

            # Map string to enum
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
        """Extract a single frame from the middle of a scene."""
        try:
            cap = cv2.VideoCapture(scene.source_file)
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
        """Generate a human-readable reasoning string for the classification."""
        reasons = []

        if audio and audio.vow_keywords_found:
            reasons.append(f"vow keywords detected: {audio.vow_keywords_found}")
        if audio and audio.has_speech:
            reasons.append(f"speech present ({audio.speech_ratio:.0%} of scene)")
        if visual and visual.face_count > 0:
            reasons.append(f"{visual.face_count} face(s) detected")
        if visual and visual.dominant_emotion:
            reasons.append(f"dominant emotion: {visual.dominant_emotion.value}")
        if visual and visual.motion_intensity > 0.3:
            reasons.append(f"high motion ({visual.motion_intensity:.2f})")

        if not reasons:
            reasons.append("classified by visual features")

        return f"Classified as {predicted_type.value}: " + "; ".join(reasons)
