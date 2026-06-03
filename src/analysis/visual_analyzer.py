"""
Visual analysis module.

Analyzes video frames for faces, emotions, shot composition,
and image quality. Uses MediaPipe for face detection and
DeepFace for emotion recognition — all local, no API needed.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.settings import get_settings
from src.core.exceptions import VisualAnalysisError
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

    For each scene, samples frames and evaluates:
    - Face count and positions
    - Emotional expressions (happy, sad, surprise, etc.)
    - Shot composition quality (rule of thirds)
    - Image sharpness (blur detection)
    - Brightness/exposure
    - Motion intensity
    """

    def __init__(self):
        self.settings = get_settings()
        self._face_detector = None
        self._deepface_available = None

    @property
    def face_detector(self):
        """Lazy-load MediaPipe face detection."""
        if self._face_detector is None:
            try:
                import mediapipe as mp

                self._face_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,  # full-range model
                    min_detection_confidence=self.settings.face_detection_confidence,
                )
                logger.info("  MediaPipe face detector loaded")
            except ImportError:
                logger.warning("MediaPipe not installed — using OpenCV Haar cascade fallback")
                self._face_detector = "haar"

        return self._face_detector

    @property
    def deepface_available(self) -> bool:
        """Check if DeepFace is available for emotion recognition."""
        if self._deepface_available is None:
            try:
                from deepface import DeepFace  # noqa: F401

                self._deepface_available = True
            except ImportError:
                self._deepface_available = False
                logger.warning("DeepFace not installed — emotion recognition disabled")

        return self._deepface_available

    def analyze_scenes(
        self,
        scenes: list[Scene],
        keyframes_dir: Optional[str | Path] = None,
    ) -> list[VisualAnalysis]:
        """
        Run visual analysis on all scenes.

        Args:
            scenes: List of detected scenes.
            keyframes_dir: Optional pre-extracted keyframes directory.

        Returns:
            List of VisualAnalysis results, one per scene.
        """
        logger.info(f"Running visual analysis on {len(scenes)} scenes...")
        results = []

        for i, scene in enumerate(scenes):
            analysis = self._analyze_single_scene(scene)
            results.append(analysis)

            if (i + 1) % 20 == 0:
                log_progress(i + 1, len(scenes), "scenes analyzed (visual)")

        logger.info(f"  ✓ Visual analysis complete for {len(results)} scenes")
        return results

    def _analyze_single_scene(self, scene: Scene) -> VisualAnalysis:
        """Analyze a single scene by sampling frames from the video."""
        frames = self._sample_frames(scene, num_frames=3)

        if not frames:
            return VisualAnalysis(scene_id=scene.scene_id)

        # Aggregate analysis across sampled frames
        all_faces = []
        composition_scores = []
        brightness_values = []
        blur_scores = []
        motion_values = []

        prev_frame = None
        for timestamp, frame in frames:
            # Face detection
            faces = self._detect_faces(frame, timestamp)
            all_faces.extend(faces)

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

        # Determine dominant emotion
        dominant_emotion = self._get_dominant_emotion(all_faces)

        return VisualAnalysis(
            scene_id=scene.scene_id,
            face_count=max(
                len([f for f in all_faces if abs(f.timestamp - t) < 0.1])
                for t, _ in frames
            ) if frames and all_faces else 0,
            faces=all_faces[:10],  # cap at 10 to keep data manageable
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
            cap = cv2.VideoCapture(scene.source_file)
            if not cap.isOpened():
                logger.debug(f"Cannot open video for scene {scene.scene_id}")
                return []

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames = []

            # Sample at start, middle, end of scene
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

        except Exception as e:
            logger.debug(f"Frame sampling failed for scene {scene.scene_id}: {e}")
            return []

    def _detect_faces(
        self, frame: np.ndarray, timestamp: float
    ) -> list[FaceDetection]:
        """Detect faces in a frame using MediaPipe or Haar cascade."""
        faces = []
        h, w = frame.shape[:2]

        detector = self.face_detector

        if detector == "haar":
            return self._detect_faces_haar(frame, timestamp)

        if detector is None:
            return []

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)

            if results.detections:
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    confidence = detection.score[0] if detection.score else 0.0

                    face_box = {
                        "x": int(bbox.xmin * w),
                        "y": int(bbox.ymin * h),
                        "width": int(bbox.width * w),
                        "height": int(bbox.height * h),
                    }

                    # Try emotion recognition
                    emotion, emotion_conf = self._detect_emotion(frame, face_box)

                    faces.append(FaceDetection(
                        timestamp=timestamp,
                        bounding_box=face_box,
                        confidence=confidence,
                        emotion=emotion,
                        emotion_confidence=emotion_conf,
                    ))

        except Exception as e:
            logger.debug(f"Face detection error at t={timestamp:.1f}: {e}")

        return faces

    def _detect_faces_haar(
        self, frame: np.ndarray, timestamp: float
    ) -> list[FaceDetection]:
        """Fallback face detection using OpenCV Haar cascade."""
        faces = []

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

            detections = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )

            for (x, y, w, h) in detections:
                face_box = {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
                emotion, emotion_conf = self._detect_emotion(frame, face_box)

                faces.append(FaceDetection(
                    timestamp=timestamp,
                    bounding_box=face_box,
                    confidence=0.7,  # Haar doesn't provide confidence
                    emotion=emotion,
                    emotion_confidence=emotion_conf,
                ))

        except Exception as e:
            logger.debug(f"Haar face detection failed: {e}")

        return faces

    def _detect_emotion(
        self, frame: np.ndarray, face_box: dict
    ) -> tuple[Optional[EmotionType], float]:
        """Detect emotion from a face region using DeepFace."""
        if not self.deepface_available:
            return None, 0.0

        try:
            from deepface import DeepFace

            # Crop face region (with some padding)
            x, y = face_box["x"], face_box["y"]
            w, h = face_box["width"], face_box["height"]

            pad = int(max(w, h) * 0.2)
            y1 = max(0, y - pad)
            y2 = min(frame.shape[0], y + h + pad)
            x1 = max(0, x - pad)
            x2 = min(frame.shape[1], x + w + pad)

            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                return None, 0.0

            analysis = DeepFace.analyze(
                face_crop,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )

            if isinstance(analysis, list):
                analysis = analysis[0]

            dominant = analysis.get("dominant_emotion", "neutral")
            emotions = analysis.get("emotion", {})
            confidence = emotions.get(dominant, 0.0) / 100.0

            # Map to our enum
            emotion_map = {
                "happy": EmotionType.HAPPY,
                "sad": EmotionType.SAD,
                "surprise": EmotionType.SURPRISE,
                "neutral": EmotionType.NEUTRAL,
                "angry": EmotionType.ANGRY,
                "fear": EmotionType.FEAR,
                "disgust": EmotionType.DISGUST,
            }

            return emotion_map.get(dominant, EmotionType.NEUTRAL), confidence

        except Exception as e:
            logger.debug(f"Emotion detection failed: {e}")
            return None, 0.0

    def _score_composition(self, frame: np.ndarray) -> float:
        """
        Score the shot composition using the rule of thirds.

        Checks if interesting content (edges, faces) falls near
        the intersection points of a rule-of-thirds grid.
        """
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            # Detect edges
            edges = cv2.Canny(gray, 50, 150)

            # Rule of thirds intersection points
            thirds_x = [w // 3, 2 * w // 3]
            thirds_y = [h // 3, 2 * h // 3]

            # Check edge density near intersection points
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

            # Normalize to 0-1
            return min(score / 4.0 * 2, 1.0)

        except Exception:
            return 0.5

    def _measure_brightness(self, frame: np.ndarray) -> float:
        """Measure average brightness of a frame (0-1)."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return float(np.mean(gray) / 255.0)
        except Exception:
            return 0.5

    def _measure_blur(self, frame: np.ndarray) -> float:
        """
        Measure blur level using Laplacian variance.

        Returns 0-1 where 0=sharp, 1=very blurry.
        """
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            # Normalize: high variance = sharp, low = blurry
            threshold = self.settings.blur_threshold
            sharpness = min(laplacian_var / threshold, 1.0)
            return 1.0 - sharpness  # invert so 0=sharp, 1=blurry

        except Exception:
            return 0.5

    def _measure_motion(
        self, prev_frame: np.ndarray, curr_frame: np.ndarray
    ) -> float:
        """Measure motion between two frames using frame differencing."""
        try:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

            # Resize for faster processing
            size = (160, 90)
            prev_small = cv2.resize(prev_gray, size)
            curr_small = cv2.resize(curr_gray, size)

            diff = cv2.absdiff(prev_small, curr_small)
            motion = float(np.mean(diff) / 255.0)

            return min(motion * 5, 1.0)  # scale up for sensitivity

        except Exception:
            return 0.0

    def _get_dominant_emotion(
        self, faces: list[FaceDetection]
    ) -> Optional[EmotionType]:
        """Find the most common emotion across all detected faces."""
        emotions = [f.emotion for f in faces if f.emotion is not None]

        if not emotions:
            return None

        # Count occurrences
        counts = {}
        for e in emotions:
            counts[e] = counts.get(e, 0) + 1

        return max(counts, key=counts.get)
