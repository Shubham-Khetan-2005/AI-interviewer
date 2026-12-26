"""Measure only the official start call, with offline starter-kit bundles."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from interviewer.copilot import Copilot
from interviewer.metrics import Measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("starter_kit", type=Path)
    parser.add_argument("--allow-python-fallback", action="store_true")
    parser.add_argument("--repeats", default=3, type=int)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("At least one preparation trial is required")
    kit = args.starter_kit.resolve()
    sys.path.insert(0, str(kit))
    from harness.candidate import load_candidate, prepare_run_folder, start_params
    from harness.reference import Reference
    from harness.validate import validate_transcript

    runs = []
    for folder in sorted((kit / "candidates").glob("candidate_*")):
        candidate = load_candidate(str(folder))
        with TemporaryDirectory() as run:
            data, _ = prepare_run_folder(candidate, run)
            params = start_params(candidate, data)
            trials = []
            for _ in range(args.repeats):
                with Measure() as measured:
                    copilot = Copilot(allow_python_fallback=args.allow_python_fallback)
                    brief = copilot.start(**params)
                problems, warnings = validate_transcript(
                    {"calls": [{"method": "start", "params": params, "result": brief}]},
                    Reference(run),
                )
                digest = sha256(json.dumps(brief, sort_keys=True).encode()).hexdigest()
                prepared = copilot.preparation
                trials.append({
                    **asdict(measured),
                    "brief_sha256": digest,
                    "validation_problems": len(problems),
                    "validation_warnings": len(warnings),
                    "parsers": sorted({item.parser for repo in prepared.repositories.values() for item in repo.parsed}),
                    "chunks": len(prepared.evidence_by_id),
                    "verified_claims": sum(claim["status"] == "verified" for p in brief["projects"] for claim in p["claims"]),
                })
            runs.append({"candidate": folder.name, "trials": trials})
    if not runs:
        parser.error("No starter-kit candidates found")
    print(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
