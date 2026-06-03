# Narrative-Driven Auto-Editor

> An AI-powered pipeline that transforms raw wedding footage into a cinematic 3-minute highlight film — automatically.

Given hours of multi-camera footage, the agent analyzes every scene for speech, emotion, and composition, maps the best moments to a narrative arc, and renders a final film with transitions and colour grading — no manual editing required.

---

## How it works — exact pipeline flow

The pipeline runs as nine sequential stages, orchestrated by `AutoEditorAgent` in [`src/agent/orchestrator.py`](src/agent/orchestrator.py).

```
footage/
  └── raw video files (MP4, MOV, …)
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 1 · INGEST                                               │
│  VideoLoader reads every file/directory, validates containers,  │
│  and produces a VideoMetadata object per camera.                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 2 · PREPROCESS                                           │
│  Preprocessor generates three artefacts per camera:            │
│    • output/temp/proxy/<camera>.mp4   — scaled-down proxy       │
│    • output/temp/audio/<camera>.wav   — extracted audio track   │
│    • output/temp/frames/<camera>/     — sampled keyframes       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 3 · SCENE DETECTION                                      │
│  SceneDetector.detect_all runs PySceneDetect on the proxies     │
│  and returns a list of Scene objects (start, end, camera_id).   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
┌──────────────────────┐   ┌────────────────────────────────────┐
│  Stage 4 · AUDIO     │   │  Stage 5 · VISUAL                  │
│  AudioAnalyzer sends │   │  VisualAnalyzer sends sampled       │
│  each WAV to Groq    │   │  frames to Gemini Vision, which     │
│  Whisper. Returns:   │   │  returns per-scene:                 │
│  • full transcript   │   │   • face count & positions          │
│  • vow/speech flags  │   │   • dominant emotion                │
│  • energy score      │   │   • composition quality score       │
└──────────┬───────────┘   └──────────────┬─────────────────────┘
           │                              │
           └──────────────┬───────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 6 · SCENE CLASSIFICATION                                 │
│  SceneClassifier merges audio + visual signals and asks Gemini  │
│  to label each scene:                                           │
│    preparation · processional · ceremony · vows · ring_exchange │
│    first_kiss · recessional · first_dance · speeches · candid   │
│    emotional_reaction · cake_cutting · bouquet_toss · reception │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 7 · NARRATIVE MAPPING & MOMENT RANKING                   │
│  NarrativeArcEngine loads the chosen arc from                   │
│  config/narrative_arcs.yaml (e.g. journey_of_love).             │
│  map_scene_to_phase assigns each scene to an arc phase.         │
│  MomentRanker scores every scene on:                            │
│    emotion intensity · audio significance · composition quality  │
│    · arc phase fit · target duration compliance                 │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 8 · EDL GENERATION                                       │
│  EditDecisionGenerator.generate builds an EditDecisionList —    │
│  an ordered list of clips with in-points, out-points, and       │
│  transition type for each cut.                                  │
│  In --dry-run mode the EDL is exported to output/edl.json       │
│  and the pipeline stops here.                                   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  Stage 9 · RENDER                                               │
│  ClipSelector.extract_clips writes each clip to                 │
│  output/temp/clips/ using FFmpeg.                               │
│  TransitionEngine applies crossfades, dissolves, and colour     │
│  grades per phase.                                              │
│  Renderer concatenates everything into                          │
│  output/temp/temp_concat.mp4 then encodes the final film at     │
│  output/highlight_<arc>.<format>                                │
└─────────────────────────────────────────────────────────────────┘
                           │
                           ▼
              output/highlight_journey_of_love.mp4
```

---

## Pipeline outputs

| Path | Description |
|---|---|
| `output/highlight_<arc>.<format>` | **Final highlight film** |
| `output/auto_editor.log` | Full stage-by-stage log of the run |
| `output/edl.json` | Edit Decision List (written on `--dry-run`) |
| `output/temp/proxy/` | Scaled-down proxy videos used for analysis |
| `output/temp/audio/` | Extracted WAV files, one per camera |
| `output/temp/frames/<camera_id>/` | Sampled keyframes used for visual analysis |
| `output/temp/clips/` | Individual clips extracted according to the EDL |
| `output/temp/temp_concat.mp4` | Intermediate concatenated file before final encode |

---

## Assets — pipeline artefacts from a real run

The `assets/` folder contains screenshots and a sample output captured from an actual pipeline execution.

### Extracted audio track

The WAV file written to `output/temp/audio/` — fed into Groq Whisper for transcription, vow detection, and energy scoring.

![Extracted audio WAV file](assets/audio.png)

---

### Sampled keyframes

Frames sampled from each scene at regular intervals and stored in `output/temp/frames/<camera_id>/`. Each frame is sent to Gemini Vision for face and emotion detection.

![Sampled keyframes directory](assets/frames.png)

---

### A single keyframe used for visual analysis

One representative frame from a scene, showing what Gemini Vision receives as input. The API returns face count, dominant emotion, and a composition quality score.

![Single keyframe sent to Gemini Vision](assets/example_of_frame.png)

---

### Extracted clips

Short MP4 clips written to `output/temp/clips/` by `ClipSelector`, one per EDL entry, before transitions and colour grading are applied.

![Extracted clips directory](assets/clips.png)

---

### A single extracted clip

One clip after extraction, before the `TransitionEngine` applies its crossfade or dissolve grade.

![Single extracted clip](assets/example_of_clip.png)

---

### Final highlight film preview

Preview frame from the rendered output — `output/highlight_journey_of_love.mp4` — after all transitions and colour grading have been applied.

![Final highlight film preview](assets/image_of_final.png)


---

## Narrative arcs

Arcs are defined in [`config/narrative_arcs.yaml`](config/narrative_arcs.yaml). Each arc specifies phases, target durations, preferred scene types, and transition styles.

### Journey of Love *(default)*

| Phase | Target | Scene types | Emotion target |
|---|---|---|---|
| Anticipation | ~30 s | preparation, candid | excitement |
| The Arrival | ~20 s | processional, candid, emotional reaction | awe |
| Sacred Moments | ~50 s | ceremony, vows, ring exchange, emotional reaction | deep emotion |
| The Promise | ~20 s | first kiss, recessional | joy |
| Celebration | ~40 s | first dance, speeches, cake cutting, bouquet toss, reception | happiness |
| Finale | ~20 s | candid, emotional reaction | warmth |

### Eternal Bond

A more intimate arc. Longer sacred moments, softer cuts (dissolves throughout), and less time on the reception. Focuses on the personal connection between the couple rather than the party.

### Celebration of Joy

A high-energy arc. Quick hard cuts, maximum time on the reception and dancing, briefer ceremony section. Best suited for upbeat, party-focused highlights.

---

## Tech stack

| Component | Technology |
|---|---|
| Video processing | FFmpeg + OpenCV |
| Scene detection | PySceneDetect |
| Speech-to-text | Groq Whisper API |
| Visual analysis | Google Gemini Vision API |
| Face & emotion detection | Google Gemini Vision API |
| Scene classification | Google Gemini API |
| LLM reasoning / orchestration | Google Gemini API |
| Data validation | Pydantic v2 |

---

## Installation

### Prerequisites

- Python 3.10+
- FFmpeg in system PATH (or set `FFMPEG_PATH` in `.env`)

### Setup

```bash
# Clone the repository
git clone https://github.com/Shubham-kumar2311/Narrative-Driven-Auto-Editor.git
cd Narrative-Driven-Auto-Editor

# Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env — set GEMINI_API_KEY and GROQ_API_KEY
```

### API keys

| Key | Where to get it | Used for |
|---|---|---|
| `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | Visual analysis, classification, LLM reasoning |
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) | Whisper audio transcription |

---

## Usage

### Command line

```bash
# Process footage with the default narrative arc (journey_of_love, 3 min)
python -m src.main --input ./footage/ --output ./output/

# Choose a specific arc and target duration
python -m src.main --input ./footage/ --arc journey_of_love --duration 180
python -m src.main --input ./footage/ --arc eternal_bond --duration 180
python -m src.main --input ./footage/ --arc celebration_of_joy --duration 180

# Dry run — run all analysis stages and export EDL, skip rendering
python -m src.main --input ./footage/ --dry-run

# Enable verbose (DEBUG) logging
python -m src.main --input ./footage/ --verbose
```

### Python API

```python
from src.agent.orchestrator import AutoEditorAgent

agent = AutoEditorAgent(
    input_dir="./footage/",
    output_dir="./output/",
    narrative_arc="journey_of_love",
    target_duration=180,   # seconds
)

result = agent.run()
print(f"Highlight film saved to: {result.output_path}")
```

#### Inspect pipeline state mid-run

```python
summary = agent.get_state_summary()
# {
#   "current_stage": "render",
#   "videos_loaded": 3,
#   "scenes_detected": 142,
#   "moments_ranked": 89,
#   "edl_clips": 24,
#   "highlight_rendered": True,
#   "errors": []
# }
```

#### Save full pipeline state to disk

```python
agent.save_state("./output/pipeline_state.json")
```

---

## Project structure

```
Narrative-Driven-Auto-Editor/
│
├── config/
│   ├── settings.py              # Global settings (Pydantic)
│   └── narrative_arcs.yaml      # Arc definitions — phases, durations, transitions
│
├── src/
│   ├── main.py                  # CLI entry point (Click)
│   ├── core/
│   │   ├── schemas.py           # Pydantic data models (Scene, EDL, HighlightFilm, …)
│   │   ├── logger.py            # Structured logging helpers
│   │   └── exceptions.py        # Custom exception hierarchy
│   ├── ingestion/
│   │   ├── video_loader.py      # Loads and validates input files → VideoMetadata
│   │   └── preprocessor.py      # Generates proxies, WAV files, and keyframes
│   ├── analysis/
│   │   ├── scene_detector.py    # PySceneDetect wrapper → Scene objects
│   │   ├── audio_analyzer.py    # Groq Whisper transcription + energy scoring
│   │   ├── visual_analyzer.py   # Gemini Vision face/emotion/composition analysis
│   │   └── scene_classifier.py  # Gemini-powered scene labelling
│   ├── narrative/
│   │   ├── arc_engine.py        # Loads arc YAML, maps scenes to phases
│   │   ├── moment_ranker.py     # Scores and ranks moments per phase
│   │   └── edit_decision.py     # Generates the EditDecisionList (EDL)
│   ├── assembly/
│   │   ├── clip_selector.py     # Extracts clips via FFmpeg
│   │   ├── transition_engine.py # Applies crossfades, dissolves, colour grades
│   │   └── renderer.py          # Concatenates clips and encodes final film
│   └── agent/
│       ├── orchestrator.py      # AutoEditorAgent — runs all nine stages in order
│       └── tools.py             # Tool wrappers called by the orchestrator
│
├── assets/                      # Screenshots and sample output from a real run
├── footage/                     # Drop raw input videos here
├── output/                      # Pipeline outputs (auto-created)
├── tests/                       # Unit and integration tests
├── .env.example                 # Environment variable template
└── requirements.txt
```

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

---

## License

MIT — see [LICENSE](LICENSE) for details.

## Contributing

Open an issue first to discuss any proposed changes before submitting a pull request.
