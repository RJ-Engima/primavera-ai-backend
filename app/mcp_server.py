from __future__ import annotations

import argparse
from typing import Literal, cast

from app.config import get_settings
from app.services.mcp_tools import ToolProfile, build_mcp_server


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for the standalone Primavera P6 MCP 2.x server."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Primavera P6 Enterprise AI MCP 2.x Server")
    parser.add_argument(
        "--profile",
        choices=("basic", "review", "full"),
        default=settings.mcp_tool_profile,
        help="Tool exposure tier (basic for small local models, review for auditors, full for governed writes).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport protocol.",
    )
    args = parser.parse_args(argv)
    server = build_mcp_server(profile=cast(ToolProfile, args.profile))
    server.run(transport=cast(Literal["stdio", "sse", "streamable-http"], args.transport))


if __name__ == "__main__":
    main()
