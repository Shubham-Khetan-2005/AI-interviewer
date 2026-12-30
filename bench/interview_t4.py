"""Run realistic multi-turn Phase 2 interviews on Qwen3-8B via llama-server and the official harness."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep, strftime
from urllib.error import URLError
from urllib.request import Request

from bench.eval_compare_t4 import CASES as SHARED_QA_CASES, _check_case as _check_shared_case
from bench.feasibility import runtime_environment, stop_server, verify
from interviewer.copilot import Copilot
from interviewer.inference import LlamaServer
from interviewer.metrics import Measure
from interviewer.ranking import rank_candidates


def run_controlled_qa_suite(client: LlamaServer, starter_kit: Path, run_root: Path) -> list[dict]:
    from harness.candidate import load_candidate, prepare_run_folder, start_params

    preps = {}
    for cand_id in sorted({c["candidate"] for c in SHARED_QA_CASES}):
        candidate = load_candidate(str(starter_kit / "candidates" / cand_id))
        data_dir, _ = prepare_run_folder(candidate, str(run_root / f"controlled_data_{cand_id}"))
        preps[cand_id] = start_params(candidate, data_dir, "copilot")

    results = []
    for spec in SHARED_QA_CASES:
        copilot = Copilot(model=client, llm_timeout_seconds=14.0, precompute_slots=0)
        copilot.start(**preps[spec["candidate"]])
        copilot.suggest()
        copilot.asked(spec["question"])
        t0 = monotonic()
        feedback = copilot.record(spec["answer"])
        elapsed = round(monotonic() - t0, 3)
        notes = copilot.notes()
        turn = copilot.session.turns[-1]
        passed, expectation = _check_shared_case(spec, list(turn.claims), feedback, notes)
        results.append({
            "case": spec["name"],
            "candidate": spec["candidate"],
            "passed": passed,
            "expectation": expectation,
            "latency_seconds": elapsed,
            "question": spec["question"],
            "answer": spec["answer"],
            "retrieved_snippets": turn.retrieved_snippets,
            "raw_model_output": turn.raw_model_output,
            "validated_claims": list(turn.claims),
            "feedback": feedback,
            "notes_counts": {k: len(notes[k]) for k in ("verified", "contradicted", "unclear")},
            "used_fallback": turn.used_fallback,
            "fallback_reason": turn.fallback_reason,
        })
    return results


def _coherent_answer_for_question(question: str, cand_id: str, turn: int) -> str:
    q = question.casefold()
    if turn == 2:
        return "Yes."  # Intentional vague answer to verify adaptive follow-up.
    if cand_id == "candidate_01":
        if "search" in q or "query" in q or "find" in q:
            return "selfchat.search.find splits the query into lowercase words and matches notes where every query word is a prefix of a note word, sorting by score then newest id."
        if "raft" in q or "tlawng" in q or "canvas" in q or "river" in q or "collide" in q or "game" in q:
            return "I built Tlawng Raft as a plain JavaScript 2D canvas river game using src/world.js, src/collide.js, src/spawner.js, and src/storage.js with no external libraries."
        if "store" in q or "jsonl" in q or "persist" in q or "selfchat" in q:
            return "I implemented selfchat.store.Store as an append-only JSONL file (~/.selfchat.jsonl) so corrupted trailing lines are skipped safely on all()."
        return "I don't recall the exact implementation details of that module without checking."
    if "json.java" in q or ("json" in q and "apiserver" not in q and "route" not in q):
        return "Json.java implements a zero-dependency recursive-descent JSON parser and serializer handling objects, arrays, strings, numbers, booleans, and null."
    if "payment" in q or "refund" in q:
        return "I implemented PaymentService.pay to check OrderStatus.PLACED and call wallet.debit with totalPaise before setting PAID, and refund resets paidPaise to 0 after wallet.topUp."
    if "wallet" in q:
        return "Wallet.java stores each student's balance in integer balancePaise and provides topUp and debit methods that reject insufficient funds."
    if "apiserver" in q or "http" in q or "rest" in q or "route" in q:
        return "ApiServer uses com.sun.net.httpserver.HttpServer with a fixed 4-thread pool and dispatches Route handlers by path prefix using Json helpers."
    if "menu" in q or "veg" in q or "paise" in q:
        return "MenuSearch filters MenuItem records (which store integer pricePaise) by vegOnly, maxPricePaise, and category, then ranks across nameStarts, nameHas, and categoryHas."
    if "order" in q:
        return "OrderService creates orders in PLACED status, computes totalPaise from OrderLine items, and transitions through PAID, PREPARING, READY, and COLLECTED."
    if "notify" in q or "inbox" in q or "notification" in q:
        return "InboxNotifier and NotificationService record per-student notifications and track unread counts."
    if "splitkar" in q or "expense" in q or "settlement" in q or "ledger" in q:
        return "Splitkar parses CSV shared expenses into integer paise and greedily settles balances in at most n-1 transfers."
    if "test" in q:
        return "I wrote a custom TestRunner without external JUnit jars that runs 52 unit checks across menu, order, payment, and notification services."
    return "I don't recall the exact implementation details of that module without checking."


def run_coherent_interview(copilot: Copilot, candidate_dir: Path, out_dir: Path, mode: str,
                           job_description: Path | None = None, max_turns: int = 10) -> dict:
    from harness.candidate import load_candidate, prepare_run_folder, start_params
    from harness.interview import Session, conduct
    from harness.reference import Reference
    from harness.runner import _latency, _write_outputs, write_json
    from harness.systems import ClassSystem
    from harness.validate import validate_transcript

    class CoherentInterviewer:
        def __init__(self, cand_id: str):
            self.cand_id = cand_id
            self.last_question = ""

        def wants_turn(self, turn: int) -> bool:
            return turn <= max_turns

        def choose(self, session, turn: int, suggestion: dict, question: str | None) -> str | None:
            if question is None:
                return None
            self.last_question = question
            return question

        def answer(self, turn: int) -> str:
            return _coherent_answer_for_question(self.last_question, self.cand_id, turn)

        def after_turn(self, session) -> None:
            session.call("notes")

    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = load_candidate(str(candidate_dir))
    data_dir, ref_dir = prepare_run_folder(
        candidate,
        str(out_dir),
        job_description=str(job_description) if job_description else None,
    )
    params = start_params(candidate, data_dir, mode)
    session = Session(ClassSystem(copilot), lenient=False)
    conduct(session, CoherentInterviewer(candidate.id), params)

    reference = Reference(str(out_dir))
    problems, warnings = validate_transcript({"interview_mode": mode, "calls": session.calls}, reference)
    _write_outputs(str(out_dir), candidate.id, "class", session, mode)
    write_json(str(out_dir / "latency.json"), _latency(session.calls, session.violations))
    write_json(str(out_dir / "validation.json"), {
        "valid": not problems and session.failure is None,
        "exit_code": 2 if session.failure else (1 if problems else 0),
        "problems": problems,
        "warnings": warnings,
        "limit_violations": session.violations,
    })
    return {
        "exit_code": 2 if session.failure else (1 if problems else 0),
        "valid": not problems and session.failure is None,
        "problems": problems,
        "warnings": warnings,
        "limit_violations": session.violations,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--starter-kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("bench-results/interview-t4"))
    parser.add_argument("--backend", choices=["cuda", "metal", "cpu"], default="cuda")
    parser.add_argument("--layers", type=int, default=99)
    parser.add_argument("--model-index", type=int, default=0, help="0 = Qwen3-8B in qwen-models.json")
    parser.add_argument("--timeout", type=float, default=14.0)
    parser.add_argument("--eval-only", action="store_true", help="Run only the controlled Q&A evaluator cases")
    parser.add_argument("--interactive", action="store_true", help="Run an interactive interview where you type answers")
    parser.add_argument("--candidate", default="candidate_02", help="Candidate ID for --interactive mode")
    parser.add_argument("--mode", choices=["copilot", "ai_only"], default="copilot", help="Mode for --interactive")
    args = parser.parse_args()

    sys.path.insert(0, str(args.starter_kit))
    from harness import run as harness_run

    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.resolve().parent
    server = root / manifest["server"]["path"]
    verify(server, manifest["server"]["sha256"])
    spec = manifest["models"][args.model_index]
    model_path = root / spec["path"]
    verify(model_path, spec["sha256"])

    run_root = args.output / f"run-{strftime('%Y%m%d-%H%M%S')}"
    suffix = 2
    while run_root.exists():
        run_root = args.output / f"run-{strftime('%Y%m%d-%H%M%S')}-{suffix}"
        suffix += 1
    run_root.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    layers = 0 if args.backend == "cpu" else args.layers
    command = [
        str(server), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "1", "--ctx-size", "4096", "--threads", "4", "--n-gpu-layers",
        str(layers), "--jinja", "--reasoning", "off", "--no-context-shift", "--no-webui",
    ]
    log_path = run_root / "server-interview.log"
    client = LlamaServer(port, timeout=args.timeout, max_tokens=384)
    gpu = args.backend == "cuda"

    with log_path.open("w") as log:
        with Measure(gpu=gpu) as startup:
            process = subprocess.Popen(command, stdout=log, stderr=log, env=runtime_environment(server))
            try:
                deadline = monotonic() + 180
                while True:
                    if process.poll() is not None or monotonic() >= deadline:
                        raise RuntimeError(f"llama-server did not become ready. See {log_path}")
                    try:
                        with client.http.open(Request(f"http://127.0.0.1:{port}/health"), timeout=1):
                            break
                    except (URLError, OSError):
                        sleep(0.25)
            except BaseException:
                stop_server(process)
                raise
        warmup_ok = client.warmup(timeout=20.0)
        initial_warmup_error = client.last_warmup_error
        try:
            commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            commit_sha = "unknown"
        try:
            controlled_qa = [] if args.interactive else run_controlled_qa_suite(client, args.starter_kit, run_root)
            shared_jd = args.starter_kit / "ranking" / "job_description.md"
            shared_jd_available = shared_jd.is_file()
            summary = {
                "commit_sha": commit_sha,
                "model": spec["label"],
                "configuration": {
                    "backend": args.backend,
                    "layers": layers,
                    "timeout": args.timeout,
                    "max_tokens": client.max_tokens,
                    "interactive": args.interactive,
                    "eval_only": args.eval_only,
                    "shared_jd_available": shared_jd_available,
                },
                "run_root": str(run_root),
                "eval_only": args.eval_only,
                "startup": {**startup.__dict__, "warmup_ok": warmup_ok, "warmup_error": initial_warmup_error},
                "controlled_qa_passed": sum(1 for c in controlled_qa if c["passed"]),
                "controlled_qa_total": len(controlled_qa),
                "controlled_qa": controlled_qa,
                "runs": {},
                "ranking": None,
                "ranking_note": None,
            }
            if args.interactive:
                out_dir = run_root / f"interactive_{args.mode}_{args.candidate}"
                copilot = Copilot(model=client, llm_timeout_seconds=args.timeout)
                res = harness_run(
                    copilot,
                    candidate=str(args.starter_kit / "candidates" / args.candidate),
                    out_dir=str(out_dir),
                    mode=args.mode,
                )
                report_path = out_dir / "report.json"
                report_data = json.loads(report_path.read_text()) if report_path.is_file() else None
                summary["runs"]["interactive"] = {
                    "exit_code": res.exit_code,
                    "valid": res.valid,
                    "problems": res.problems,
                    "questions_asked": copilot.session.questions_asked if copilot.session else None,
                    "stopping_reason": copilot.session.stopping_reason if copilot.session else None,
                    "initial_precomputed_count": copilot.session.initial_precomputed_count if copilot.session else 0,
                    "questions_consumed_from_bank": copilot.session.questions_consumed_from_bank if copilot.session else 0,
                    "remaining_precomputed_count": len(copilot.session.precomputed) if copilot.session else 0,
                    "precomputed_count": len(copilot.session.precomputed) if copilot.session else 0,
                    "prep_timings": dict(copilot.session.prep_timings) if copilot.session else {},
                    "overview_sources": dict(copilot.session.overview_sources) if copilot.session else {},
                    "prep_llm_failures": list(copilot.session.prep_llm_failures) if copilot.session else [],
                    "prep_diagnostics": dict(copilot.session.prep_diagnostics) if copilot.session else {},
                    "fallback_count": copilot.session.fallback_count if copilot.session else 0,
                    "fallback_reasons": list(copilot.session.fallback_reasons) if copilot.session else [],
                    "verdict": report_data["verdict"] if report_data else None,
                }
            elif not args.eval_only:
                scenarios = [
                    ("copilot_candidate_01", "candidate_01", "copilot"),
                    ("ai_only_candidate_02", "candidate_02", "ai_only"),
                ]
                reports_for_ranking = []
                for name, cand_id, mode in scenarios:
                    out_dir = run_root / name
                    copilot = Copilot(model=client, llm_timeout_seconds=args.timeout)
                    with Measure(gpu=gpu) as run_measure:
                        res = run_coherent_interview(
                            copilot,
                            args.starter_kit / "candidates" / cand_id,
                            out_dir,
                            mode,
                            job_description=shared_jd if shared_jd_available else None,
                            max_turns=10,
                        )
                    valid_run = res["exit_code"] == 0 and res["valid"]
                    latency = json.loads((out_dir / "latency.json").read_text()) if (valid_run and (out_dir / "latency.json").is_file()) else None
                    report_data = json.loads((out_dir / "report.json").read_text()) if (valid_run and (out_dir / "report.json").is_file()) else None
                    if valid_run and report_data is not None and shared_jd_available:
                        reports_for_ranking.append({"candidate": cand_id, "report": report_data})
                    summary["runs"][name] = {
                        **res,
                        "fallback_count": copilot.session.fallback_count if copilot.session else None,
                        "fallback_reasons": list(copilot.session.fallback_reasons) if copilot.session else [],
                        "questions_asked": copilot.session.questions_asked if copilot.session else None,
                        "stopping_reason": copilot.session.stopping_reason if copilot.session else None,
                        "initial_precomputed_count": copilot.session.initial_precomputed_count if copilot.session else 0,
                        "questions_consumed_from_bank": copilot.session.questions_consumed_from_bank if copilot.session else 0,
                        "remaining_precomputed_count": len(copilot.session.precomputed) if copilot.session else 0,
                        "precomputed_count": len(copilot.session.precomputed) if copilot.session else 0,
                        "prep_timings": dict(copilot.session.prep_timings) if copilot.session else {},
                        "overview_sources": dict(copilot.session.overview_sources) if copilot.session else {},
                        "prep_llm_failures": list(copilot.session.prep_llm_failures) if copilot.session else [],
                        "prep_diagnostics": dict(copilot.session.prep_diagnostics) if copilot.session else {},
                        "verdict": report_data["verdict"] if report_data else None,
                        "measure": run_measure.__dict__,
                        "latency": latency,
                    }
                if not shared_jd_available:
                    summary["ranking_note"] = "Shared ranking job_description.md unavailable; ranking skipped."
                elif len(reports_for_ranking) >= 2:
                    summary["ranking"] = rank_candidates(reports_for_ranking)
                else:
                    summary["ranking_note"] = "Fewer than two valid runs completed on the shared JD; ranking skipped."
            (run_root / "interview_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            (args.output / "latest_interview_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary, indent=2))
        finally:
            stop_server(process)


if __name__ == "__main__":
    main()
