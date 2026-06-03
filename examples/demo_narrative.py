"""
Demo script showing programmatic usage of the Auto-Editor agent.

Run this script to see how to use the agent as a Python library
rather than through the CLI.
"""

from pathlib import Path


def run_demo():
    """Demonstrate programmatic usage of the auto-editor."""

    print("=" * 60)
    print("  Narrative-Driven Auto-Editor — Demo")
    print("=" * 60)

    # ── 1. Show available narrative arcs ──────────────────────────
    print("\n1. Available Narrative Arcs:")
    from src.narrative.arc_engine import NarrativeArcEngine

    arc_engine = NarrativeArcEngine()
    for arc_info in arc_engine.list_arcs():
        print(f"   - {arc_info['name']} ({arc_info['id']})")
        print(f"     {arc_info['description'][:60]}...")

    # ── 2. Show the pipeline stages ──────────────────────────────
    print("\n2. Pipeline Stages:")
    stages = [
        ("INGEST", "Load and validate input video files"),
        ("PREPROCESS", "Generate proxies, extract audio, sample keyframes"),
        ("DETECT", "Find scene boundaries using PySceneDetect"),
        ("ANALYZE_AUDIO", "Transcribe speech, detect vows, measure energy"),
        ("ANALYZE_VISUAL", "Detect faces, recognize emotions, score composition"),
        ("CLASSIFY", "AI-powered scene classification (CLIP + Gemini)"),
        ("NARRATE", "Map scenes to narrative arc, rank moments"),
        ("DECIDE", "Generate Edit Decision List (EDL)"),
        ("RENDER", "Assemble clips with transitions, encode final output"),
    ]
    for i, (stage, desc) in enumerate(stages, 1):
        print(f"   {i}. [{stage}] {desc}")

    # ── 3. Show how to run the agent ─────────────────────────────
    print("\n3. Running the Agent:")
    print("""
   from src.agent.orchestrator import AutoEditorAgent

   agent = AutoEditorAgent(
       input_dir="./footage/",
       output_dir="./output/",
       narrative_arc="journey_of_love",
       target_duration=180,  # 3 minutes
   )

   # Full pipeline — analyze + render
   highlight = agent.run()
   print(f"Film saved to: {highlight.output_path}")

   # Or dry run — analyze only
   agent_dry = AutoEditorAgent(
       input_dir="./footage/",
       dry_run=True,
   )
   edl = agent_dry.run()
   print(f"EDL has {len(edl.decisions)} clips")
   """)

    # ── 4. Show schema examples ──────────────────────────────────
    print("4. Data Schema Examples:")

    from src.core.schemas import Scene, SceneType, EditDecision, NarrativePhase

    scene = Scene(
        source_file="footage/cam_01.mp4",
        start_time=125.5,
        end_time=142.3,
        duration=16.8,
        camera_id="cam_01",
    )
    print(f"   Scene: {scene.model_dump_json(indent=2)[:200]}...")

    decision = EditDecision(
        scene_id=scene.scene_id,
        source_file="footage/cam_01.mp4",
        start_time=125.5,
        end_time=135.0,
        duration=9.5,
        phase=NarrativePhase.SACRED_MOMENTS,
        scene_type=SceneType.VOWS,
        camera_id="cam_01",
        score=0.92,
        order=5,
    )
    print(f"   EditDecision: {decision.model_dump_json(indent=2)[:200]}...")

    print("\n" + "=" * 60)
    print("  Demo complete! Run the agent with your own footage.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
