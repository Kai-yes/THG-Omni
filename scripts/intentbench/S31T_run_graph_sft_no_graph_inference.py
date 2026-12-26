#!/usr/bin/env python3
"""Run the selected S31L Graph-SFT adapter without graph input."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import sys
from pathlib import Path


ROOT = _thg.ROOT
INTENTBENCH_SCRIPTS = ROOT / "scripts/intentbench"

if str(INTENTBENCH_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(INTENTBENCH_SCRIPTS))

import S20_run_intentbench_matched_inference as s20


CONDITION = "graph_sft_no_graph"
s20.VALID_CONDITIONS.add(CONDITION)


if __name__ == "__main__":
    args = s20.parse_args()

    if args.condition != CONDITION:
        raise RuntimeError(
            f"This entrypoint permits only {CONDITION}, "
            f"got {args.condition}"
        )

    s20.main(args)
