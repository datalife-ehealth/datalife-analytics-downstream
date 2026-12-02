"""Run the deterministic C0-C7 identification and governance benchmark suite."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from datalife_analytics.governance_id.benchmarks import (
    render_c0_c7_markdown,
    run_c0_c7_benchmarks,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=50)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args(argv)

    summary = run_c0_c7_benchmarks(
        seed=args.seed,
        n_replications=args.replications,
        n_samples=args.n_samples,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "c0_c7_summary.json"
    markdown_path = args.output_dir / "c0_c7_table.md"
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_c0_c7_markdown(summary), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
