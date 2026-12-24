"""Put the agent under improvement on the import path.

`agent/` is supplied whole — you are building the harness that hardens it, not the agent.
It is found by walking up from this file rather than by a fixed relative path, so the
same tests run unchanged whether they sit beside the agent or a folder away from it.
"""

import sys
from pathlib import Path


def find_agent_dir(start: Path) -> Path:
    for parent in [start, *start.parents]:
        candidate = parent / "agent"
        if (candidate / "agent.py").exists():
            return candidate
    raise RuntimeError("no agent/ directory found above the tests")


AGENT_DIR = find_agent_dir(Path(__file__).resolve().parent)
sys.path.insert(0, str(AGENT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
