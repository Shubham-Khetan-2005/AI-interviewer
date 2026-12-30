"""Consolidated validation across all 6 official sample candidates, modes, repro, and ranking."""
import argparse
import json
from pathlib import Path
import resource
import socket
import subprocess
import sys
from time import monotonic, sleep, strftime
from urllib.error import URLError
from urllib.request import Request

from bench.feasibility import runtime_environment, stop_server, verify
from interviewer.copilot import Copilot
from interviewer.inference import LlamaServer
from interviewer.metrics import Measure


def validate_all(
    starter_kit: Path,
    output: Path,
    *,
    manifest_path: Path | None = None,
    backend: str = "cuda",
    layers: int = 99,
    timeout: float = 14.0,
) -> Path:
    sys.path.insert(0, str(starter_kit))
    from harness import rank as harness_rank, run as harness_run

    run_root = output.resolve() / f"validation-{strftime('%Y%m%d-%H%M%S')}"
    run_root.mkdir(parents=True, exist_ok=True)
    demo_script = starter_kit / "examples" / "scripts" / "demo_script.json"
    shared_jd = starter_kit / "ranking" / "job_description.md"
    candidates = sorted(p.name for p in (starter_kit / "candidates").iterdir() if p.is_dir())

    process = None
    client = None
    gpu = backend == "cuda"
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text())
        root = manifest_path.resolve().parent
        server = root / manifest["server"]["path"]
        verify(server, manifest["server"]["sha256"])
        spec = manifest["models"][0]
        model_path = root / spec["path"]
        verify(model_path, spec["sha256"])
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        eff_layers = 0 if backend == "cpu" else layers
        command = [
            str(server), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "--ctx-size", "4096", "--threads", "4", "--n-gpu-layers",
            str(eff_layers), "--jinja", "--reasoning", "off", "--no-context-shift", "--no-webui",
        ]
        client = LlamaServer(port, timeout=timeout, max_tokens=384)
        log_path = run_root / "server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=log, env=runtime_environment(server))
        deadline = monotonic() + 180
        while True:
            if process.poll() is not None or monotonic() >= deadline:
                stop_server(process)
                raise RuntimeError(f"llama-server did not become ready. See {log_path}")
            try:
                with client.http.open(Request(f"http://127.0.0.1:{port}/health"), timeout=1):
                    break
            except (URLError, OSError):
                sleep(0.25)
        client.warmup(timeout=20.0)

    try:
        try:
            commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            commit_sha = "unknown"

        results: dict = {
            "commit_sha": commit_sha,
            "mode": "real_model" if client is not None else "deterministic",
            "candidates": {},
            "repro": None,
            "ranking": None,
        }
        rank_run_dirs: list[str] = []

        for cand_id in candidates:
            cand_dir = starter_kit / "candidates" / cand_id
            results["candidates"][cand_id] = {}
            for mode in ("copilot", "ai_only"):
                out_dir = run_root / cand_id / mode
                cop = Copilot(
                    allow_python_fallback=(client is None),
                    model=client,
                    llm_timeout_seconds=timeout,
                    precompute_slots=10 if client is not None else 0,
                )
                with Measure(gpu=gpu) as meas:
                    res = harness_run(
                        cop,
                        candidate=str(cand_dir),
                        job_description=str(shared_jd) if mode == "copilot" else None,
                        script=str(demo_script),
                        out_dir=str(out_dir),
                        mode=mode,
                    )
                latency = json.loads((out_dir / "latency.json").read_text()) if (out_dir / "latency.json").is_file() else None
                report_data = json.loads((out_dir / "report.json").read_text()) if (out_dir / "report.json").is_file() else None
                notes_data = json.loads((out_dir / "notes.json").read_text()) if (out_dir / "notes.json").is_file() else None
                if mode == "copilot" and res.exit_code == 0 and res.valid:
                    rank_run_dirs.append(str(out_dir))
                results["candidates"][cand_id][mode] = {
                    "exit_code": res.exit_code,
                    "valid": res.valid,
                    "problems": res.problems,
                    "warnings": res.warnings,
                    "verdict": report_data["verdict"] if report_data else None,
                    "notes_counts": {k: len(notes_data[k]) for k in ("verified", "contradicted", "unclear")} if notes_data else None,
                    "latency": latency,
                    "peak_rss_ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "measure": meas.__dict__,
                }

        # Official reproducibility check on candidate_01
        repro_r1 = run_root / "repro_candidate_01" / "run1"
        repro_r2 = run_root / "repro_candidate_01" / "run2"
        r1 = harness_run(
            Copilot(allow_python_fallback=(client is None), model=client, llm_timeout_seconds=timeout, precompute_slots=0),
            candidate=str(starter_kit / "candidates" / "candidate_01"),
            script=str(demo_script),
            out_dir=str(repro_r1),
            mode="copilot",
        )
        r2 = harness_run(
            Copilot(allow_python_fallback=(client is None), model=client, llm_timeout_seconds=timeout, precompute_slots=0),
            candidate=str(starter_kit / "candidates" / "candidate_01"),
            script=str(demo_script),
            out_dir=str(repro_r2),
            mode="copilot",
        )
        identical = (
            r1.exit_code == 0 and r2.exit_code == 0
            and all(
                json.loads((repro_r1 / fname).read_text()) == json.loads((repro_r2 / fname).read_text())
                for fname in ("brief.json", "notes.json", "report.json")
            )
        )
        results["repro"] = {
            "exit_code": 0 if identical else 1,
            "identical": identical,
        }

        # Official shared-JD ranking across all valid copilot runs
        if len(rank_run_dirs) >= 2:
            rank_out = run_root / "ranking"
            rank_res = harness_rank(Copilot(allow_python_fallback=True), rank_run_dirs, out_dir=str(rank_out))
            ranking_json = json.loads((rank_out / "ranking.json").read_text()) if (rank_out / "ranking.json").is_file() else None
            results["ranking"] = {
                "exit_code": rank_res.exit_code,
                "valid": rank_res.valid,
                "problems": rank_res.problems,
                "ranking": ranking_json,
            }

        summary_path = run_root / "consolidated_validation.json"
        summary_path.write_text(json.dumps(results, indent=2) + "\n")
        (output / "latest_consolidated_validation.json").write_text(json.dumps(results, indent=2) + "\n")
        return summary_path
    finally:
        if process is not None:
            stop_server(process)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter-kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("bench-results/consolidated-validation"))
    parser.add_argument("--manifest", type=Path, default=None, help="Optional staged manifest.json for real-model validation")
    parser.add_argument("--backend", choices=["cuda", "metal", "cpu"], default="cuda")
    parser.add_argument("--layers", type=int, default=99)
    parser.add_argument("--timeout", type=float, default=14.0)
    args = parser.parse_args()
    summary = validate_all(
        args.starter_kit,
        args.output,
        manifest_path=args.manifest,
        backend=args.backend,
        layers=args.layers,
        timeout=args.timeout,
    )
    print(summary)


if __name__ == "__main__":
    main()
