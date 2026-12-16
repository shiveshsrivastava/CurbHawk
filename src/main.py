"""Unified CLI entry point for CurbHawk (demo, infer, train)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("demo", "infer", "train"):
        print("Usage: python src/main.py <demo|infer|train> [args...]")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 2)

    cmd = sys.argv.pop(1)
    if cmd == "demo":
        sys.path.insert(0, str(ROOT / "demo"))
        import demo as demo_mod

        demo_mod.main()
    elif cmd == "infer":
        from pcp import infer

        infer.main()
    else:
        from pcp import train

        train.main()


if __name__ == "__main__":
    main()
