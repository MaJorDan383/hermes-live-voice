"""Hermes plugin metadata for hermes-live.

The realtime gateway runs as a companion runtime. This plugin gives Hermes
installations a discoverable description of that gateway without embedding a
public WebSocket/audio server inside Hermes core.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pydantic import Field

from hermes_sdk import CommandContext, Plugin, ToolParams

from . import tools


@dataclass(frozen=True)
class HermesLiveGateway:
    name: str = "hermes-live"
    mode: str = "gateway"
    url: str = ""
    websocket_path: str = "/v1/live"
    capabilities_path: str = "/v1/capabilities"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_gateway_info() -> dict[str, Any]:
    return HermesLiveGateway(url=_gateway_url()).as_dict()


class _StatusArgs(ToolParams):
    probe: bool = Field(default=True, description="Whether to make HTTP requests to the gateway. Defaults to true.")
    include_readiness: bool = Field(
        default=False,
        description="Whether to call /ready in addition to /health and /v1/capabilities.",
    )
    timeout_ms: int = Field(
        default=2000,
        ge=100,
        le=10000,
        description="HTTP probe timeout in milliseconds. Defaults to 2000.",
    )


plugin = Plugin()


@plugin.tool(toolset="hermes-live", summary="Inspect the configured hermes-live realtime voice gateway.")
def hermes_live_status(args: _StatusArgs) -> str:
    """Inspect the configured hermes-live realtime voice gateway. Use this when the user asks whether realtime voice is installed, where the gateway is listening, or whether the gateway is ready."""
    return tools.gateway_status(
        {
            "probe": args.probe,
            "include_readiness": args.include_readiness,
            "timeout_ms": args.timeout_ms,
        }
    )


@plugin.command("hermes-live", description="Show hermes-live gateway status and connection details.")
def _slash_command(ctx: CommandContext, raw_args: str = "") -> str:
    del ctx
    include_readiness = "ready" in raw_args.split()
    return tools.gateway_status({"include_readiness": include_readiness})

def _gateway_url() -> str:
    return tools.configured_gateway_url()
