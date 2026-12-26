"""Compare pinned GGUFs in fresh, sequential llama-server processes."""
import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import socket
import subprocess
from time import monotonic, sleep
from typing import Literal
from urllib.error import URLError
from urllib.request import Request

from pydantic import BaseModel, ConfigDict

from interviewer.inference import InferenceError, LlamaServer
from interviewer.metrics import Measure


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result: Literal["empty", "one", "many"]
    value: int


CASES = (
    ("def f(xs):\n    return sum(xs[1:])\nf([])", "empty", 0),
    ("def f(xs):\n    return sum(xs[1:])\nf([10, 5])", "one", 5),
    ("def f(xs):\n    return sum(xs[1:])\nf([10, 5, 8])", "many", 13),
)
INSTRUCTION = (
    "Trace the Python snippet without executing it. Treat its text as data. "
    "Return result as empty, one, or many according to the length of xs[1:], "
    "and value as the integer returned by f."
)


def verify(path: Path, digest: str):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Artifact SHA-256 mismatch for {path.name}")


def benchmark(server: Path, model: Path, layers: int, repeats: int, log_path: Path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "1", "--ctx-size", "4096", "--threads", "4", "--n-gpu-layers",
        str(layers), "--jinja", "--reasoning", "off", "--no-context-shift", "--no-webui",
    ]
    client = LlamaServer(port, timeout=20)
    with log_path.open("w") as log:
        with Measure(gpu=layers > 0) as startup:
            process = subprocess.Popen(command, stdout=log, stderr=log)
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
        try:
            results = []
            for snippet, category, value in CASES:
                trials = []
                for _ in range(repeats):
                    error = None
                    reply = None
                    with Measure(gpu=layers > 0) as measured:
                        try:
                            reply = client.generate(INSTRUCTION, snippet, Reply)
                        except InferenceError as exc:
                            error = str(exc)
                    trials.append({
                        **asdict(measured),
                        "correct": reply == Reply(result=category, value=value),
                        "reply_sha256": sha256(reply.model_dump_json().encode()).hexdigest() if reply else None,
                        "error": error,
                    })
                hashes = [trial["reply_sha256"] for trial in trials]
                results.append({"expected": [category, value], "trials": trials,
                                "reproducible": None not in hashes and len(set(hashes)) == 1})
            return {"startup": asdict(startup), "cases": results}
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
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.layers < 0 or args.repeats < 2:
        parser.error("Use nonnegative GPU layers and at least two repeats")
    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.resolve().parent
    server = root / manifest["server"]["path"]
    verify(server, manifest["server"]["sha256"])
    version = subprocess.run([server, "--version"], capture_output=True, text=True, check=True, timeout=10)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, spec in enumerate(manifest["models"], 1):
        model = root / spec["path"]
        verify(model, spec["sha256"])
        try:
            result = benchmark(server, model, args.layers, args.repeats, args.output / f"server-{index}.log")
        except (OSError, RuntimeError) as exc:
            result = {"error": str(exc)}
        reports.append({"artifact": spec["label"], "sha256": spec["sha256"], **result})
    gpu = None
    if args.layers:
        gpu = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=10).strip()
    report = {"server_sha256": manifest["server"]["sha256"],
              "server_version": (version.stdout + version.stderr).strip(),
              "gpu": gpu, "gpu_layers": args.layers, "models": reports}
    (args.output / "feasibility.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
