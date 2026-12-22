"""In-process MCP 2.x protocol and workspace-sandbox security verification tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from twin_anomaly_studio.mcp_server import _resolve_sandboxed_path, create_mcp_server


def test_mcp_server_tools_resources_and_execution(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    server = create_mcp_server(workspace_root=workspace)

    # Instructions must reference the exact registered tool names (no stale aliases)
    assert "generate_anomaly_benchmark_suite" in (server.instructions or "")

    async def _run_protocol_checks() -> None:
        tools = await server.list_tools()
        tool_names = {t.name for t in tools}
        assert {
            "list_plants",
            "list_fault_modes",
            "generate_anomaly_scenario",
            "generate_anomaly_benchmark_suite",
            "inspect_dataset_manifest",
        }.issubset(tool_names)

        resources = await server.list_resources()
        res_uris = {str(r.uri) for r in resources}
        assert "twin://catalog/plants" in res_uris
        assert "twin://catalog/faults" in res_uris

        # Read both MCP resources and verify valid JSON payloads
        raw_plants = await server.read_resource("twin://catalog/plants")
        plants_text = "".join(getattr(item, "content", str(item)) for item in raw_plants)
        assert "dc_drive" in plants_text and "thermal_chamber" in plants_text

        raw_faults = await server.read_resource("twin://catalog/faults")
        faults_text = "".join(getattr(item, "content", str(item)) for item in raw_faults)
        assert "bearing_wear" in faults_text and "sensor_dropout" in faults_text

        def _assert_tool_ok(res: object) -> None:
            # MCP SDK 2.x uses snake_case `is_error` on CallToolResult (NOT `isError`)
            if hasattr(res, "is_error"):
                assert res.is_error is False, f"Unexpected MCP tool error: {res}"

        # Call list_plants via MCP tool dispatcher
        res_plants = await server.call_tool("list_plants", {})
        _assert_tool_ok(res_plants)

        # Call generate_anomaly_scenario end-to-end inside sandboxed workspace
        res_gen = await server.call_tool(
            "generate_anomaly_scenario",
            {
                "plant_type": "dc_drive",
                "fault_type": "bearing_wear",
                "severity": 0.8,
                "onset_fraction": 0.4,
                "profile": "exponential",
                "duration_s": 20.0,
                "output_dir": "mcp_out",
                "compile_pdf": False,
            },
        )
        _assert_tool_ok(res_gen)
        out_dir = workspace / "mcp_out"
        assert (out_dir / "dataset.csv").is_file()
        assert (out_dir / "dataset.parquet").is_file()
        assert (out_dir / "manifest.json").is_file()

        manifest_data = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_data["overall_status"] == "PASS"

        # Verify inspect_dataset_manifest tool on an inside-workspace manifest
        res_insp = await server.call_tool("inspect_dataset_manifest", {"manifest_path": "mcp_out/manifest.json"})
        _assert_tool_ok(res_insp)

        # Verify generate_anomaly_benchmark_suite tool inside workspace
        res_suite = await server.call_tool(
            "generate_anomaly_benchmark_suite",
            {
                "plant_type": "thermal_chamber",
                "output_dir": "mcp_suite",
                "compile_pdfs": False,
            },
        )
        _assert_tool_ok(res_suite)
        assert (workspace / "mcp_suite" / "suite_manifest.json").is_file()

    asyncio.run(_run_protocol_checks())


def test_mcp_workspace_sandbox_blocks_traversal_and_non_json(tmp_path: Path) -> None:
    workspace = tmp_path / "sandbox"
    workspace.mkdir()
    outside_json = tmp_path / "secret_outside.json"
    outside_json.write_text('{"secret": true}', encoding="utf-8")
    inside_secret_txt = workspace / "credentials.env"
    inside_secret_txt.write_text("API_KEY=do_not_read", encoding="utf-8")

    # Direct resolver unit checks
    with pytest.raises(PermissionError, match="Access denied"):
        _resolve_sandboxed_path("../secret_outside.json", workspace, require_json=True, must_exist=True)
    with pytest.raises(PermissionError, match="Access denied"):
        _resolve_sandboxed_path(str(outside_json), workspace, require_json=True, must_exist=True)
    with pytest.raises(PermissionError, match="Access denied"):
        _resolve_sandboxed_path("credentials.env", workspace, require_json=True, must_exist=True)
    with pytest.raises(PermissionError, match="Access denied"):
        _resolve_sandboxed_path("../escape_write_dir", workspace, check_write_dir=True)

    # Pre-existing escaping symlink inside output_dir must be rejected when OS supports symlinks
    escape_dir = workspace / "with_symlink"
    escape_dir.mkdir()
    try:
        (escape_dir / "dataset.csv").symlink_to(outside_json)
        symlink_created = True
    except OSError:
        symlink_created = False
    if symlink_created:
        with pytest.raises(PermissionError, match="symlink"):
            _resolve_sandboxed_path("with_symlink", workspace, check_write_dir=True)

    # End-to-end MCP tool call security checks (strictly verifies PermissionError / Access denied!)
    server = create_mcp_server(workspace_root=workspace)

    async def _assert_blocked(tool_name: str, args: dict[str, object]) -> None:
        try:
            res = await server.call_tool(tool_name, args)
        except Exception as exc:
            # MCP 2.x wraps uncaught tool exceptions in UnexpectedToolError with original PermissionError in __cause__
            cause = exc.__cause__ or exc
            assert isinstance(cause, PermissionError) and "Access denied" in str(cause), (
                f"Expected PermissionError ('Access denied') as cause, got {type(exc).__name__} -> {type(cause).__name__}: {cause}"
            )
            return
        # MCP SDK 2.x uses CallToolResult.is_error (boolean), NOT isError
        assert getattr(res, "is_error", False) is True, (
            f"Expected MCP CallToolResult(is_error=True) for {tool_name}({args}), got {res}"
        )
        assert "Access denied" in str(res), f"Expected 'Access denied' in tool error payload, got {res}"

    async def _run_security_checks() -> None:
        await _assert_blocked("inspect_dataset_manifest", {"manifest_path": "../secret_outside.json"})
        await _assert_blocked("inspect_dataset_manifest", {"manifest_path": str(outside_json)})
        await _assert_blocked("inspect_dataset_manifest", {"manifest_path": "credentials.env"})
        await _assert_blocked(
            "generate_anomaly_scenario",
            {"output_dir": "../escape_out", "duration_s": 10.0, "compile_pdf": False},
        )
        await _assert_blocked(
            "generate_anomaly_scenario",
            {"output_dir": "ok_out", "spec_json_path": str(outside_json), "duration_s": 10.0, "compile_pdf": False},
        )
        await _assert_blocked(
            "generate_anomaly_benchmark_suite",
            {"output_dir": "../escape_suite", "compile_pdfs": False},
        )

    asyncio.run(_run_security_checks())
    assert not (tmp_path / "escape_out").exists()
    assert not (tmp_path / "escape_suite").exists()
