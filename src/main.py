"""
CLI entry point for the Narrative-Driven Auto-Editor.

Usage:
    python -m src.main --input ./footage/ --output ./output/
    python -m src.main --input ./footage/ --arc journey_of_love --duration 180
    python -m src.main --input ./footage/ --dry-run --verbose
"""

import argparse
import sys
from pathlib import Path

from src.core.logger import setup_logging, get_logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="narrative-auto-editor",
        description=(
            "AI-powered narrative-driven video editor for wedding footage. "
            "Analyzes raw footage, identifies key moments, and assembles "
            "a cinematic highlight film following a narrative arc."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input ./footage/ --output ./output/
  %(prog)s --input ./footage/ --arc journey_of_love --duration 180
  %(prog)s --input video.mp4 --dry-run --verbose
  %(prog)s --list-arcs

Narrative Arcs:
  journey_of_love    Classic wedding story: anticipation → ceremony → celebration
  eternal_bond       Intimate focus on quiet, tender moments
  celebration_of_joy Upbeat, high-energy party highlights
        """,
    )

    parser.add_argument(
        "--input", "-i",
        type=str,
        help="Path to input video file or directory of footage",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./output",
        help="Output directory for the highlight film (default: ./output)",
    )
    parser.add_argument(
        "--arc", "-a",
        type=str,
        default="journey_of_love",
        help="Narrative arc to follow (default: journey_of_love)",
    )
    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=180,
        help="Target duration in seconds (default: 180 = 3 minutes)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze only — generate EDL without rendering",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose debug logging",
    )
    parser.add_argument(
        "--list-arcs",
        action="store_true",
        help="List all available narrative arcs and exit",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="Whisper model size: tiny, base, small, medium, large",
    )

    return parser.parse_args()


def list_narrative_arcs() -> None:
    """Print all available narrative arcs."""
    from src.narrative.arc_engine import NarrativeArcEngine

    engine = NarrativeArcEngine()
    arcs = engine.list_arcs()

    print("\nAvailable Narrative Arcs:")
    print("=" * 60)

    for arc in arcs:
        print(f"\n  {arc['id']}")
        print(f"    Name:     {arc['name']}")
        print(f"    Phases:   {arc['phases']}")
        print(f"    Duration: {arc['duration']}s")
        print(f"    {arc['description'][:80]}...")

    print()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # List arcs mode
    if args.list_arcs:
        list_narrative_arcs()
        sys.exit(0)

    # Validate input
    if not args.input:
        print("Error: --input is required. Use --help for usage information.")
        sys.exit(1)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input path not found: {args.input}")
        sys.exit(1)

    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=log_level)

    logger = get_logger("main")

    # Override whisper model if specified
    if args.whisper_model:
        from config.settings import get_settings
        settings = get_settings()
        settings.whisper_model_size = args.whisper_model

    # Create and run the agent
    from src.agent.orchestrator import AutoEditorAgent

    try:
        agent = AutoEditorAgent(
            input_dir=str(input_path),
            output_dir=args.output,
            narrative_arc=args.arc,
            target_duration=args.duration,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )

        result = agent.run()

        # Print result summary
        if hasattr(result, "output_path"):
            print(f"\n✓ Highlight film saved to: {result.output_path}")
            print(f"  Duration: {result.duration:.1f}s")
            print(f"  Clips: {result.num_clips}")
        else:
            print(f"\n✓ EDL generated (dry run)")
            print(f"  Clips: {len(result.decisions)}")
            print(f"  Duration: {result.actual_duration:.1f}s")

    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
