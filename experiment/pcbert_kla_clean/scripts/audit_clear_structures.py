"""Audit AlphaFold model coverage and sampled site contacts on the locked split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from pcbert_kla_clean.structure_audit import audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--proteome", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--coordinate-sample", type=int, default=24)
    args = parser.parse_args()
    report = audit(args.manifest, args.proteome, args.output_dir,
                   workers=args.workers, coordinate_sample=args.coordinate_sample)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("api_errors", "coordinate_samples")}, indent=2), flush=True)
    print(f"API errors: {len(report['api_errors'])}; coordinate samples: "
          f"{len(report['coordinate_samples'])}", flush=True)


if __name__ == "__main__":
    main()
