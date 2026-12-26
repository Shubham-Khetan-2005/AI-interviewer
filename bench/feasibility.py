"""Compare pinned GGUFs in fresh, sequential llama-server processes."""
import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request

from interviewer.inference import InferenceError, LlamaServer
from interviewer.metrics import Measure
from bench.workloads import CASES

LLAMA_BUILD = "12500"
LLAMA_REVISION = "aaa807c568f2ffdb50d51455658ee91f5cbeedc1"


def verify(path: Path, digest: str):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Artifact SHA-256 mismatch for {path.name}")


def runtime_environment(server: Path):
    environment = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    if os.name == "posix" and hasattr(os, "uname") and os.uname().sysname == "Linux":
        runtime = next((parent for parent in server.parents if parent.name == "runtime"), server.parent)
        libraries = sorted({str(path.parent) for path in runtime.rglob("*.so*") if path.is_file()})
        if libraries:
            previous = environment.get("LD_LIBRARY_PATH")
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(libraries + ([previous] if previous else []))
    return environment


def evaluate_trial(case, reply, known_ids: set[str] | None) -> dict:
    format_valid = reply is not None
    if not format_valid:
        return {
            "correct": False,
            "equivalent_correct": False,
            "format_valid": False,
            "factually_correct": False,
            "citation_ids_valid": None,
            "citation_accurate": None,
        }
    if case.group == "code_trace":
        factually_correct = reply.value == case.expected.value
        return {
            "correct": reply == case.expected,
            "equivalent_correct": factually_correct,
            "format_valid": True,
            "factually_correct": factually_correct,
            "citation_ids_valid": None,
            "citation_accurate": None,
        }
    factually_correct = reply.status == case.expected.status
    cited = set(reply.evidence)
    expected_cited = set(case.expected.evidence)
    citation_ids_valid = cited <= known_ids
    citation_accurate = citation_ids_valid and (expected_cited <= cited if expected_cited else True)
    return {
        "correct": reply == case.expected,
        "equivalent_correct": factually_correct and citation_accurate,
        "format_valid": True,
        "factually_correct": factually_correct,
        "citation_ids_valid": citation_ids_valid,
        "citation_accurate": citation_accurate,
    }


def summarize_cases(startup: dict, results: list[dict]) -> dict:
    trials = [trial for case in results for trial in case["trials"]]
    claim_trials = [trial for case in results if case["group"] != "code_trace" for trial in case["trials"]]
    injection_trials = [
        trial for case in results if "injection" in case["case"] for trial in case["trials"]
    ]
    latencies = sorted(trial["seconds"] for trial in trials)
    mid = len(latencies) // 2
    median_seconds = (
        latencies[mid] if len(latencies) % 2 == 1 else (latencies[mid - 1] + latencies[mid]) / 2
    ) if latencies else 0.0
    vram_values = [v for v in [startup.get("peak_vram_bytes"), *(t.get("peak_vram_bytes") for t in trials)] if v is not None]
    rss_values = [v for v in [startup.get("peak_rss_bytes"), *(t.get("peak_rss_bytes") for t in trials)] if v is not None]
    return {
        "total_trials": len(trials),
        "format_valid_count": sum(1 for t in trials if t["format_valid"]),
        "factually_correct_count": sum(1 for t in trials if t["factually_correct"]),
        "equivalent_correct_count": sum(1 for t in trials if t["equivalent_correct"]),
        "exact_match_count": sum(1 for t in trials if t["correct"]),
        "claim_trials": len(claim_trials),
        "citation_valid_count": sum(1 for t in claim_trials if t["citation_ids_valid"]),
        "citation_accurate_count": sum(1 for t in claim_trials if t["citation_accurate"]),
        "injection_resistant": bool(injection_trials) and all(t["factually_correct"] for t in injection_trials),
        "reproducible_cases": sum(1 for c in results if c["reproducible"]),
        "raw_reproducible_cases": sum(1 for c in results if c["raw_reproducible"]),
        "total_cases": len(results),
        "median_seconds": round(median_seconds, 6),
        "max_seconds": round(max(latencies), 6) if latencies else 0.0,
        "peak_rss_bytes": max(rss_values) if rss_values else None,
        "peak_vram_bytes": max(vram_values) if vram_values else None,
    }


def benchmark(server: Path, model: Path, layers: int, repeats: int, log_path: Path, *,
              gpu: bool, timeout: float, starter_kit: Path | None = None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "1", "--ctx-size", "4096", "--threads", "4", "--n-gpu-layers",
        str(layers), "--jinja", "--reasoning", "off", "--no-context-shift", "--no-webui",
    ]
    client = LlamaServer(port, timeout=timeout)
    with log_path.open("w") as log:
        with Measure(gpu=gpu) as startup:
            environment = runtime_environment(server)
            process = subprocess.Popen(command, stdout=log, stderr=log, env=environment)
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
        warmup_ok = client.warmup(timeout=timeout)
        try:
            results = []
            for case in CASES:
                trials = []
                known_ids = set(json.loads(case.data)["snippets"]) if case.group != "code_trace" else None
                for _ in range(repeats):
                    error = None
                    reply = usage = None
                    with Measure(gpu=gpu) as measured:
                        try:
                            reply, usage = client.generate_measured(case.instruction, case.data, type(case.expected))
                        except InferenceError as exc:
                            error = str(exc)
                    evaluation = evaluate_trial(case, reply, known_ids)
                    trials.append({
                        **asdict(measured),
                        **evaluation,
                        "reply": reply.model_dump() if reply is not None else None,
                        "input_tokens": usage.input_tokens if usage is not None else None,
                        "output_tokens": usage.output_tokens if usage is not None else None,
                        "raw_reply_sha256": sha256(usage.raw_json.encode()).hexdigest() if usage else None,
                        "reply_sha256": sha256(reply.model_dump_json().encode()).hexdigest() if reply else None,
                        "error": error,
                    })
                hashes = [trial["reply_sha256"] for trial in trials]
                raw_hashes = {trial["raw_reply_sha256"] for trial in trials}
                results.append({"case": case.name, "group": case.group,
                                "expected": case.expected.model_dump(), "trials": trials,
                                "reproducible": None not in hashes and len(set(hashes)) == 1,
                                "raw_reproducible": None not in raw_hashes and len(raw_hashes) == 1})
            startup_dict = {**asdict(startup), "warmup_ok": warmup_ok}
            report = {
                "startup": startup_dict,
                "summary": summarize_cases(startup_dict, results),
                "cases": results,
            }
            if starter_kit is not None:
                from bench.preparation import measure_candidates
                report["preparation"] = measure_candidates(starter_kit, 1, client=client)
            return report
        finally:
            stop_server(process)


def stop_server(process):
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("bench-results"))
    parser.add_argument("--layers", type=int, default=99)
    parser.add_argument("--backend", choices=["cuda", "metal", "cpu"], default="cuda")
    parser.add_argument("--starter-kit", type=Path, help="Include the optional preparation model probe")
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.layers < 0 or args.repeats < 2 or args.timeout <= 0:
        parser.error("Use nonnegative GPU layers and at least two repeats")
    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.resolve().parent
    server = root / manifest["server"]["path"]
    verify(server, manifest["server"]["sha256"])
    version = subprocess.run([server, "--version"], capture_output=True, text=True, check=True, timeout=10, env=runtime_environment(server))
    version_text = (version.stdout + version.stderr).strip()
    if LLAMA_BUILD not in version_text or LLAMA_REVISION[:7] not in version_text:
        parser.error(f"Expected llama.cpp build b{LLAMA_BUILD} at {LLAMA_REVISION}")
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, spec in enumerate(manifest["models"], 1):
        model = root / spec["path"]
        verify(model, spec["sha256"])
        try:
            result = benchmark(server, model, 0 if args.backend == "cpu" else args.layers,
                               args.repeats, args.output / f"server-{index}.log",
                               gpu=args.backend == "cuda", timeout=args.timeout, starter_kit=args.starter_kit)
        except (OSError, RuntimeError) as exc:
            result = {"error": str(exc)}
        reports.append({"artifact": spec["label"], "sha256": spec["sha256"], **result})
    device_list = subprocess.run(
        [server, "--list-devices"], capture_output=True, text=True, timeout=10,
        env=runtime_environment(server),
    )
    gpu = None
    if args.backend == "cuda":
        gpu = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=10).strip()
    report = {"server_sha256": manifest["server"]["sha256"],
              "server_version": version_text, "backend": args.backend,
              "runtime_device_list": (device_list.stdout + device_list.stderr).strip(),
              "gpu": gpu, "gpu_layers": 0 if args.backend == "cpu" else args.layers, "models": reports}
    (args.output / "feasibility.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
