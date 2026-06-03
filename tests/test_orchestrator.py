"""Tests for the agent orchestrator."""

import pytest
from unittest.mock import patch, MagicMock, PropertyMock
from pathlib import Path

from src.core.schemas import PipelineState, VideoMetadata
from src.agent.tools import AgentTools


class TestAgentTools:
    """Tests for the agent tool definitions."""

    def test_tools_initialization(self):
        """Agent tools should initialize cleanly."""
        tools = AgentTools()
        assert tools._components == {}

    def test_get_or_create_caches(self):
        """Components should be cached after first creation."""
        tools = AgentTools()

        mock_factory = MagicMock(return_value="component_instance")
        result1 = tools._get_or_create("test_comp", mock_factory)
        result2 = tools._get_or_create("test_comp", mock_factory)

        assert result1 == result2
        assert mock_factory.call_count == 1  # created only once

    def test_ingest_missing_path(self):
        """Should raise FileNotFoundError for missing input."""
        tools = AgentTools()

        with pytest.raises(FileNotFoundError):
            tools.ingest_video("/nonexistent/path/footage")


class TestPipelineState:
    """Tests for the pipeline state model."""

    def test_initial_state(self):
        """Fresh pipeline state should have empty lists."""
        state = PipelineState()

        assert state.current_stage == "initialized"
        assert len(state.video_metadata) == 0
        assert len(state.scenes) == 0
        assert len(state.classifications) == 0
        assert state.edl is None
        assert state.highlight_film is None
        assert len(state.errors) == 0

    def test_state_tracks_errors(self):
        """Pipeline state should accumulate errors."""
        state = PipelineState()
        state.errors.append("Test error 1")
        state.errors.append("Test error 2")

        assert len(state.errors) == 2

    def test_state_stage_transitions(self):
        """State should track current stage."""
        state = PipelineState()

        state.current_stage = "ingest"
        assert state.current_stage == "ingest"

        state.current_stage = "scene_detection"
        assert state.current_stage == "scene_detection"


class TestAutoEditorAgent:
    """Tests for the main orchestrator agent."""

    def test_import_agent(self):
        """Agent should be importable without errors."""
        from src.agent.orchestrator import AutoEditorAgent
        assert AutoEditorAgent is not None

    def test_agent_get_state_summary(self):
        """Agent should return a valid state summary."""
        from src.agent.orchestrator import AutoEditorAgent

        # Use a temp path that won't cause issues
        agent = AutoEditorAgent(
            input_dir="./test_footage",
            output_dir="./test_output",
            dry_run=True,
        )

        summary = agent.get_state_summary()

        assert "current_stage" in summary
        assert "videos_loaded" in summary
        assert "scenes_detected" in summary
        assert "errors" in summary
        assert summary["videos_loaded"] == 0
