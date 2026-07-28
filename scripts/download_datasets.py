from __future__ import annotations

import argparse
import json
from pathlib import Path

import gdown

from semres_ct.data.splitting import write_jsonl
from semres_ct.data.xlcost import (
    ARCHIVE_FILE_ID,
    ARCHIVE_SHA256,
    build_three_language_records,
    extract_translation_subset,
)
from semres_ct.utils.manifest import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and normalize the official XLCoST data.")
    parser.add_argument(
        "--archive", type=Path, default=Path("data/downloaded/XLCoST_data.zip")
    )
    parser.add_argument(
        "--extract-dir", type=Path, default=Path("data/downloaded/xlcost_extracted")
    )
    parser.add_argument("--output", type=Path, default=Path("data/raw/xlcost.jsonl"))
    parser.add_argument(
        "--provenance", type=Path, default=Path("data/metadata/xlcost_provenance.json")
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    args.archive.parent.mkdir(parents=True, exist_ok=True)
    if args.force_download or not args.archive.exists():
        result = gdown.download(id=ARCHIVE_FILE_ID, output=str(args.archive), quiet=False)
        if result is None:
            raise RuntimeError("XLCoST download failed")
    digest = file_sha256(args.archive)
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"XLCoST archive hash mismatch: expected {ARCHIVE_SHA256}, got {digest}")
    translation_root = extract_translation_subset(args.archive, args.extract_dir)
    records, provenance = build_three_language_records(translation_root)
    if not records:
        raise ValueError("No complete Java/Python/C++ records were produced")
    write_jsonl(args.output, records)
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.write_text(
        json.dumps(
            {
                **provenance,
                "raw_output": str(args.output),
                "raw_output_sha256": file_sha256(args.output),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} complete three-language problems to {args.output}")


if __name__ == "__main__":
    main()

