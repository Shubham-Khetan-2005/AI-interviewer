"""Measure the official start path and an optional, separate local-model experiment."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from interviewer.copilot import Copilot
from interviewer.inference import InferenceError, LlamaServer
from interviewer.metrics import Measure


def model_probe(preparation, client):
    from bench.workloads import CHECK, ClaimResult

    for project in preparation.brief.projects:
        if not project.repo or not project.claims:
            continue
        claim = project.claims[0].claim
        hits = preparation.index.search(claim, repo=project.repo, limit=3)
        if not hits:
            continue
        snippets = {f"code_{i}": chunk.text[:2400] for i, (chunk, _) in enumerate(hits, 1)}
        data = json.dumps({"claim": claim, "snippets": snippets})
        try:
            reply, usage = client.generate_measured(CHECK, data, ClaimResult)
            return {
                "status": reply.status,
                "returned_known_ids": all(evidence in snippets for evidence in reply.evidence),
                "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            }
        except InferenceError as error:
            return {"error": str(error)}
    return {"error": "No matching claim and source context"}


def measure_candidates(kit, repeats, *, allow_python_fallback=False, client=None):
    sys.path.insert(0, str(kit.resolve()))
    try:
        from harness.candidate import load_candidate, prepare_run_folder, start_params
        from harness.reference import Reference
        from harness.validate import validate_transcript
    finally:
        sys.path.pop(0)
    runs = []
    for folder in sorted((kit / "candidates").glob("candidate_*")):
        candidate = load_candidate(str(folder))
        with TemporaryDirectory() as run:
            data, _ = prepare_run_folder(candidate, run)
            params = start_params(candidate, data)
            trials = []
            for _ in range(repeats):
                with Measure() as measured:
                    copilot = Copilot(allow_python_fallback=allow_python_fallback)
                    brief = copilot.start(**params)
                    prepared = copilot.preparation
                probe = None
                if client:
                    with Measure() as inference:
                        probe = model_probe(prepared, client)
                    probe.update(asdict(inference))
                problems, warnings = validate_transcript(
                    {"calls": [{"method": "start", "params": params, "result": brief}]},
                    Reference(run),
                )
                digest = sha256(json.dumps(brief, sort_keys=True).encode()).hexdigest()
                trials.append({
                    **asdict(measured), "model_probe": probe,
                    "combined_seconds": measured.seconds + probe["seconds"] if probe else None,
                    "brief_sha256": digest,
                    "validation_problems": len(problems),
                    "validation_warnings": len(warnings),
                })
            repositories = prepared.repositories
            coverage = {}
            for name, repo in repositories.items():
                coverage[name] = {
                    "parsed_sources": sum(item.parser in {"tree-sitter", "python-ast"} and not item.malformed
                                          for item in repo.parsed),
                    "languages": sorted({item.source.language for item in repo.parsed
                                         if item.parser in {"tree-sitter", "python-ast"}}),
                    "unsupported_or_failed": [
                        item.source.path for item in repo.parsed
                        if item.parser in {"unavailable", "failed"} or item.malformed
                    ],
                    "skipped": getattr(repo.repository, "skipped", {}),
                    "chunks": len(repo.chunks),
                    "relevance": [match.requirement.id for match in repo.matches],
                    "retrieval_examples": [
                        {"requirement": match.requirement.id, "terms": match.raw_terms,
                         "path": match.evidence.path, "lines": [match.evidence.start_line, match.evidence.end_line]}
                        for match in repo.matches
                    ],
                }
            runs.append({
                "candidate": folder.name,
                "projects": len(prepared.projects),
                "repos": coverage,
                "claims_extracted": sum(len(project.claims) for project in prepared.projects),
                "claim_checks": dict(Counter(claim["status"] for p in brief["projects"] for claim in p["claims"])),
                "requirements": [{"id": req.id, "label": req.label, "priority": req.priority} for req in prepared.requirements],
                "project_order": [p.name for p in prepared.projects],
                "trials": trials,
            })
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("starter_kit", type=Path)
    parser.add_argument("--allow-python-fallback", action="store_true")
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--llama-port", type=int, help="Run a shadow claim check per candidate with this local server")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("At least one preparation trial is required")
    client = LlamaServer(port=args.llama_port, timeout=20) if args.llama_port else None
    runs = measure_candidates(args.starter_kit, args.repeats,
                              allow_python_fallback=args.allow_python_fallback, client=client)
    if not runs:
        parser.error("No starter-kit candidates found")
    print(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
