"""Server entry point for TraceAI."""

import argparse
import os
import sys
from pathlib import Path

import uvicorn

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import ensure_data_dirs, get_settings, setup_logging
from app.security import install_log_redaction


def parse_args(default_host: str, default_port: int, default_reload: bool) -> argparse.Namespace:
    """Parse CLI overrides for server host, port, and auto-reload."""
    parser = argparse.ArgumentParser(description="Run the TraceAI backend server.")
    parser.add_argument(
        "--host",
        default=default_host,
        help=f"Bind host (default: {default_host}, env: TRACEAI_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"Bind port (default: {default_port}, env: TRACEAI_PORT)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        default=default_reload,
        help="Watch backend/app for code changes and auto-reload (env: TRACEAI_RELOAD)",
    )
    return parser.parse_args()


def main() -> None:
    """Initialize runtime directories/logging and start Uvicorn."""
    os.chdir(BACKEND_DIR)
    settings = get_settings()
    args = parse_args(
        default_host=settings.TRACEAI_HOST,
        default_port=settings.TRACEAI_PORT,
        default_reload=settings.TRACEAI_RELOAD,
    )
    ensure_data_dirs(settings)
    setup_logging(settings)
    install_log_redaction()

    run_kwargs: dict[str, object] = {
        "host": args.host,
        "port": args.port,
        "reload": args.reload,
    }
    if args.reload:
        run_kwargs["reload_dirs"] = [str(BACKEND_DIR / "app")]

    uvicorn.run("app.main:create_app", factory=True, **run_kwargs)


if __name__ == "__main__":
    main()
