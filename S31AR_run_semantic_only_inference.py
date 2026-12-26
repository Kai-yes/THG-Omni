
#!/usr/bin/env python3
"""
S31AP: Plain-text Evidence Inference

Reuse the original S31AC inference pipeline.

Changes:
1. Use S31AP plain-text evidence instead of S31R structured evidence.
2. Save results to an independent S31AP output directory.
3. Map old IntentBench video paths to the current server.

The original S31AC and S31T2 scripts are not modified.
"""

import thg_paths as _thg

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

# Original S31AC inference script
SOURCE = (
    ROOT
    / "scripts"
    / "intentbench"
    / "S31AC_run_full_predicted_graph_inference.py"
)

# Converted plain-text graph files
PLAIN_TEXT_ROOT = (
    ROOT
    / "outputs"
    / "intentbench"
    / "s31ar_semantic_only_graph_v1"
)

# Independent S31AP inference outputs
OUTPUT_ROOT = (
    ROOT
    / "outputs"
    / "intentbench"
    / "s31ar_semantic_only_inference_v1"
)

# Old server dataset root
OLD_VIDEO_ROOT = _thg.INTENT

# Actual dataset root on the current server
NEW_VIDEO_ROOT = _thg.INTENT


def main():

    # Load the original S31AC inference module
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"S31AC script not found: {SOURCE}"
        )

    spec = importlib.util.spec_from_file_location(
        "s31ac_plaintext_module",
        SOURCE,
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    # Replace only the graph input and output directories
    if not (PLAIN_TEXT_ROOT / "graphs").is_dir():
        raise FileNotFoundError(
            f"Plain-text graph directory not found: "
            f"{PLAIN_TEXT_ROOT / 'graphs'}"
        )

    module.CORRECT_GRAPH_ROOT = PLAIN_TEXT_ROOT
    module.OUTPUT_ROOT = OUTPUT_ROOT

    # Keep the original video resolver for existing valid paths
    original_resolve_video = (
        module.s31t2.resolve_video_path
    )

    video_path_keys = (
        "video_path",
        "video_abs_path",
        "resolved_video_path",
        "local_video_path",
        "video",
    )

    mapping_printed = False

    def resolve_local_video(row):
        nonlocal mapping_printed

        raw = next(
            (
                row[key]
                for key in video_path_keys
                if row.get(key) not in (None, "")
            ),
            None,
        )

        if raw is None:
            return original_resolve_video(row)

        old_path = Path(str(raw))

        # Case 1: The original path is already valid
        if old_path.is_file():
            return old_path.resolve()

        # Case 2: Map the old IntentBench root to the new one
        try:
            relative_path = old_path.relative_to(
                OLD_VIDEO_ROOT
            )
        except ValueError:
            # Other video paths retain their original behavior
            return original_resolve_video(row)

        new_path = NEW_VIDEO_ROOT / relative_path

        if not new_path.is_file():
            raise FileNotFoundError(
                "IntentBench video not found.\n"
                f"Original path: {old_path}\n"
                f"Mapped path:   {new_path}"
            )

        if not mapping_printed:
            print("\nVideo path mapping confirmed:")
            print("  Original:", old_path)
            print("  Actual:  ", new_path)
            mapping_printed = True

        return new_path.resolve()

    # Replace the resolver only for this Python process
    module.s31t2.resolve_video_path = (
        resolve_local_video
    )

    # Delegate inference to S31AC using correct_graph mode
    sys.argv = [
        sys.argv[0],
        "--graph_condition",
        "correct_graph",
        *sys.argv[1:],
    ]

    args = module.parse_args()

    # Keep S31AP outputs separate
    args.output_root = OUTPUT_ROOT

    print("=" * 65)
    print("S31AP: Plain-text Evidence Inference")
    print("=" * 65)
    print("Original inference script:", SOURCE)
    print("Plain-text graph root:", PLAIN_TEXT_ROOT)
    print("Output directory:", OUTPUT_ROOT)
    print("Old video root:", OLD_VIDEO_ROOT)
    print("New video root:", NEW_VIDEO_ROOT)
    print("Training root:", args.training_root)
    print("Max samples:", args.max_samples)
    print("=" * 65)

    # Run the original S31AC pipeline
    module.main(args)


if __name__ == "__main__":
    main()
