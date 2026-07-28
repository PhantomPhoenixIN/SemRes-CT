from __future__ import annotations

import argparse
from pathlib import Path

from semres_ct.evaluation.execution import evaluate_prediction_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run conservative execution checks for predictions.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument(
        "--allow-untrusted-code",
        action="store_true",
        help="Required because this executes dataset references and model predictions.",
    )
    args = parser.parse_args()
    if not args.allow_untrusted_code:
        raise SystemExit(
            "Refusing to execute code without --allow-untrusted-code. "
            "Run only in an isolated runtime."
        )
    summary = evaluate_prediction_file(args.input, args.output, timeout=args.timeout)
    print(summary)


if __name__ == "__main__":
    main()
