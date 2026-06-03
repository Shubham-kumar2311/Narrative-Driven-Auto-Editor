# 🎬 Narrative-Driven Auto-Editor

An AI-powered agent that transforms raw wedding footage into a cinematic highlight film, following a predefined narrative arc like **"The Journey of Love"**.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎥 **Intelligent Scene Detection** | Automatically detects cuts, transitions, and scene boundaries in raw footage |
| 🎤 **Speech & Vow Recognition** | Transcribes audio using Groq Cloud API (Whisper) to identify vows, speeches, and key dialogue |
| 😊 **Emotion Analysis** | Detects faces and recognizes emotions (joy, tears, surprise) via Gemini Vision for moment scoring |
| 📸 **Camera Angle Selection** | Evaluates shot quality and picks the best angle for each moment |
| 📖 **Narrative Arc Engine** | Maps moments to story phases (Anticipation → Ceremony → Celebration → Finale) |
| 🎞️ **Automated Assembly** | Cuts, transitions, and renders a polished 3-minute highlight film |
| 🤖 **Agent Orchestration** | LLM-powered agent coordinates the full pipeline with intelligent decision-making |

## 🏗️ Architecture

```
Raw Footage (1 hr) ──► Ingestion ──► Analysis Pipeline ──► Narrative Engine ──► Assembly ──► Highlight Film (3 min)
                         │               │                      │                  │
                    Video Loading    Scene Detection         Arc Matching      Clip Selection
                    Preprocessing    Audio Analysis          Moment Ranking    Transitions
                    Frame Extract    Visual Analysis         EDL Generation    Rendering
                                    Classification
```

### Pipeline Stages

1. **Ingestion** — Load raw footage, extract audio, generate proxy frames
2. **Scene Detection** — Identify shot boundaries using PySceneDetect
3. **Audio Analysis** — Transcribe speech (Groq Whisper API), detect music, analyze energy
4. **Visual Analysis** — Face detection, emotion recognition (Gemini Vision API), composition scoring
5. **Scene Classification** — AI-powered labeling (Gemini API)
6. **Narrative Engine** — Map moments to "The Journey of Love" arc, rank by importance
7. **Assembly** — Select best clips, apply transitions, render final film

## 🛠️ Tech Stack (100% Free)

| Component | Technology | Cost |
|---|---|---|
| Video Processing | FFmpeg + OpenCV | Free |
| Scene Detection | PySceneDetect | Free |
| Speech-to-Text | Groq Cloud API (Whisper) | Free tier |
| Visual Classification | Google Gemini Vision API | Free tier |
| Face Detection | Google Gemini Vision API | Free tier |
| Emotion Recognition | Google Gemini Vision API | Free tier |
| LLM Reasoning | Google Gemini API | Free tier |
| Data Validation | Pydantic | Free |

## 📦 Installation

### Prerequisites

- Python 3.10+
- FFmpeg installed and in PATH

### Setup

```bash
# Clone the repository
git clone https://github.com/Shubham-kumar2311/Narrative-Driven-Auto-Editor.git
cd Narrative-Driven-Auto-Editor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your Gemini and Groq API keys (both have generous free tiers)
```

## 🚀 Usage

### Command Line

```bash
# Basic usage — process footage with default narrative arc
python -m src.main --input ./footage/ --output ./output/

# Specify narrative arc and target duration
python -m src.main --input ./footage/ --arc "journey_of_love" --duration 180

# Dry run — analyze only, don't render
python -m src.main --input ./footage/ --dry-run

# Verbose logging
python -m src.main --input ./footage/ --verbose
```

### Python API

```python
from src.agent.orchestrator import AutoEditorAgent

# Initialize the agent
agent = AutoEditorAgent(
    input_dir="./footage/",
    output_dir="./output/",
    narrative_arc="journey_of_love",
    target_duration=180  # seconds
)

# Run the full pipeline
result = agent.run()
print(f"Highlight film saved to: {result.output_path}")
```

## 📖 Narrative Arcs

### The Journey of Love (Default)

| Phase | Duration | Scene Types | Emotion |
|---|---|---|---|
| Anticipation | ~30s | Preparation, getting ready | Excitement, nervousness |
| The Arrival | ~20s | Processional, venue shots | Awe, anticipation |
| Sacred Moments | ~45s | Ceremony, vows, ring exchange | Deep emotion, tears |
| The Promise | ~20s | First kiss, recessional | Joy, celebration |
| Celebration | ~30s | First dance, speeches, party | Happiness, fun |
| Finale | ~15s | Candid moments, departure | Warmth, love |

### Eternal Bond (Alternative)

A more intimate arc focusing on close-up emotions and quiet moments.

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📂 Project Structure

```
├── config/                  # Configuration & narrative arc definitions
│   ├── settings.py         # Global settings (Pydantic)
│   └── narrative_arcs.yaml # Narrative arc definitions
├── src/
│   ├── main.py             # CLI entry point
│   ├── core/               # Schemas, logging, exceptions
│   ├── ingestion/          # Video loading & preprocessing
│   ├── analysis/           # Scene, audio, visual analysis
│   ├── narrative/          # Narrative engine & moment ranking
│   ├── assembly/           # Clip selection & rendering
│   └── agent/              # Agent orchestrator & tools
├── tests/                  # Unit & integration tests
└── examples/               # Demo scripts & configs
```

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions welcome! Please open an issue first to discuss proposed changes.
