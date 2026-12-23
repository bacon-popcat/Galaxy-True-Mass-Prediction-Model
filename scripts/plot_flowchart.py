#!/usr/bin/env python3
"""Generate Figure 1: overview flowchart of the three-stage burst-aware pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/plot_flowchart.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jwst_mass.plotting import plot_pipeline_flowchart
from jwst_mass.utils import configure_plotting


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the pipeline architecture flowchart (Figure 1)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./outputs/results/fig1_pipeline_flowchart.png"),
        help="Destination PNG path (default: ./outputs/results/fig1_pipeline_flowchart.png).",
    )
    parser.add_argument("--show-plots", action="store_true", help="Display the figure interactively.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plotting(show_plots=args.show_plots)
    plot_pipeline_flowchart(args.output, show=args.show_plots)
    print(f"Saved pipeline flowchart to {args.output.resolve()}")


if __name__ == "__main__":
    main()