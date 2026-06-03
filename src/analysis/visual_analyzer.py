"""
Visual analysis module.

Analyzes video frames for faces, emotions, shot composition,
and image quality. Uses Google Gemini API (free tier) for face and
emotion detection, and OpenCV for basic math (blur, brightness).

No local ML models used.
"""

import base64
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.settings import get_settings
from src.core.logger import get_logger, log_progress
from src.core.schemas import (
    EmotionType,
    FaceDetection,
    Scene,
    VisualAnalysis,
)

logger = get_logger("visual_analyzer")


class VisualAnalyzer:
    """
    Analyzes visual content of video frames.

    For each scene, evaluates:
    - Face count and emotions (via Gemini API)
    - Shot composition quality (rule of thirds via OpenCV)
    - Image sharpness (blur detection via OpenCV)
    - Brightness/exposure (via OpenCV)
    - Motion intensity (frame diff via OpenCV)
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
                    "GEMINI_API_KEY not set. Visual analysis will be limited. "
                    "Get a free key at https://aistudio.google.com/apikey"
                )
                return None

            try:
                import google.generativeai as genai

                genai.configure(api_key=api_key)
                self._gemini_model = genai.GenerativeModel("gemini-1.5-flash")
                logger.info("  ✓ Gemini API client initialized")
            except ImportError:
                logger.warning("google-generativeai not installed")
                return None
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
                return None

        return self._gemini_model

    def analyze_scenes(
        self,
        scenes: list[Scene],
    ) -> list[VisualAnalysis]:
        """
        Run visual analysis on all scenes.

        Args:
            scenes: List of detected scenes.

        Returns:
            List of VisualAnalysis results, one per scene.
        """
        logger.info(f"Running visual analysis on {len(scenes)} scenes...")
        results = []

        for i, scene in enumerate(scenes):
            analysis = self._analyze_single_scene(scene)
            results.append(analysis)

            if (i + 1) % 10 == 0:
                log_progress(i + 1, len(scenes), "scenes analyzed (visual)")

        logger.info(f"  ✓ Visual analysis complete for {len(results)} scenes")
        return results

    def _analyze_single_scene(self, scene: Scene) -> VisualAnalysis:
        """Analyze a single scene by sampling frames."""
        frames = self._sample_frames(scene, num_frames=3)

        if not frames:
            return VisualAnalysis(scene_id=scene.scene_id)

        composition_scores = []
        brightness_values = []
        blur_scores = []
        motion_values = []

        prev_frame = None
        for timestamp, frame in frames:
            # Composition score
            comp_score = self._score_composition(frame)
            composition_scores.append(comp_score)

            # Brightness
            brightness = self._measure_brightness(frame)
            brightness_values.append(brightness)

            # Blur detection
            blur = self._measure_blur(frame)
            blur_scores.append(blur)

            # Motion (frame difference)
            if prev_frame is not None:
                motion = self._measure_motion(prev_frame, frame)
                motion_values.append(motion)

            prev_frame = frame

        # Use the middle frame for AI face/emotion detection
        mid_frame = frames[len(frames) // 2][1]
        face_count, dominant_emotion = self._detect_faces_and_emotion(mid_frame)

        return VisualAnalysis(
            scene_id=scene.scene_id,
            face_count=face_count,
            faces=[],  # Not storing individual bounding boxes to save memory
            dominant_emotion=dominant_emotion,
            composition_score=np.mean(composition_scores) if composition_scores else 0.0,
            brightness=np.mean(brightness_values) if brightness_values else 0.0,
            blur_score=np.mean(blur_scores) if blur_scores else 0.0,
            motion_intensity=np.mean(motion_values) if motion_values else 0.0,
        )

    def _sample_frames(
        self, scene: Scene, num_frames: int = 3
    ) -> list[tuple[float, np.ndarray]]:
        """Sample frames from a scene at evenly spaced intervals."""
        try:
            cap = cv2.VideoCapture(str(scene.source_file))
            if not cap.isOpened():
                return []

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames = []

            if scene.duration <= 0:
                return []

            timestamps = [
                scene.start_time + (scene.duration * i / max(num_frames - 1, 1))
                for i in range(num_frames)
            ]

            for ts in timestamps:
                frame_num = int(ts * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if ret:
                    frames.append((ts, frame))

            cap.release()
            return frames
        except Exception:
            return []

    def _detect_faces_and_emotion(
        self, frame: np.ndarray
    ) -> tuple[int, Optional[EmotionType]]:
        """
        Use Gemini API to count faces and determine dominant emotion.
        """
        model = self.gemini_client
        if model is None:
            return 0, None

        try:
            # Resize frame to save bandwidth
            h, w = frame.shape[:2]
            max_dim = 800
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            # Encode as JPEG
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            image_bytes = base64.b64encode(buffer).decode("utf-8")

            prompt = """
            Analyze this image of a wedding video frame and return ONLY JSON.
            Look for people's faces. How many faces are clearly visible?
            If there are people, what is the dominant emotion of the main subjects?
            Choose one of: happy, sad, surprise, angry, fear, disgust, neutral.
            If no faces are visible, return face_count: 0 and emotion: "neutral".
            Format: {"face_count": 2, "emotion": "happy"}
            """

            content_parts = [
                prompt,
                {"mime_type": "image/jpeg", "data": image_bytes},
            ]

            response = model.generate_content(content_parts)
            text = response.text.strip()

            # Parse JSON from response
            import re
            match = re.search(r'\{[^}]+\}', text)
            if match:
                data = json.loads(match.group())
                count = int(data.get("face_count", 0))
                emotion_str = str(data.get("emotion", "neutral")).lower()

                # Map to enum
                try:
                    emotion = EmotionType(emotion_str)
                except ValueError:
                    emotion = EmotionType.NEUTRAL

                return count, emotion

            return 0, None

        except Exception as e:
            logger.debug(f"Gemini face detection failed: {e}")
            return 0, None

    def _score_composition(self, frame: np.ndarray) -> float:
        """Score the shot composition using the rule of thirds (math only)."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            edges = cv2.Canny(gray, 50, 150)
            thirds_x = [w // 3, 2 * w // 3]
            thirds_y = [h // 3, 2 * h // 3]

            score = 0.0
            region_size = min(w, h) // 8

            for tx in thirds_x:
                for ty in thirds_y:
                    x1 = max(0, tx - region_size)
                    x2 = min(w, tx + region_size)
                    y1 = max(0, ty - region_size)
                    y2 = min(h, ty + region_size)

                    region = edges[y1:y2, x1:x2]
                    if region.size > 0:
                        density = np.mean(region) / 255.0
                        score += density

            return min(score / 4.0 * 2, 1.0)
        except Exception:
            return 0.5

    def _measure_brightness(self, frame: np.ndarray) -> float:
        """Measure average brightness of a frame (math only)."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return float(np.mean(gray) / 255.0)
        except Exception:
            return 0.5

    def _measure_blur(self, frame: np.ndarray) -> float:
        """Measure blur level using Laplacian variance (math only)."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            threshold = self.settings.blur_threshold
            sharpness = min(laplacian_var / threshold, 1.0)
            return 1.0 - sharpness  # 0=sharp, 1=blurry
        except Exception:
            return 0.5

    def _measure_motion(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
        """Measure motion between two frames (math only)."""
        try:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

            size = (160, 90)
            prev_small = cv2.resize(prev_gray, size)
            curr_small = cv2.resize(curr_gray, size)

            diff = cv2.absdiff(prev_small, curr_small)
            motion = float(np.mean(diff) / 255.0)

            return min(motion * 5, 1.0)
        except Exception:
            return 0.0
