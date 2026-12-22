"""Run evals without the CLI: `uv run python evals/run_evals.py intent [--limit N]`.

Same as `agent-os eval <name>`; the logic lives in app/evals.py.
"""

import sys

from app.cli import app

if __name__ == "__main__":
    sys.exit(app(["eval", *sys.argv[1:]]))
