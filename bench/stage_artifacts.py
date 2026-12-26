"""Stage pinned benchmark artifacts before running offline."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12500"
ARCHIVES = {
    "metal": ("llama-b12500-bin-macos-arm64.tar.gz",),
    "cuda": ("llama-b12500-bin-ubuntu-cuda-12.8-x64.tar.gz",
             "cudart-llama-b12500-bin-ubuntu-cuda-12.8-x64.tar.gz"),
}
SMOKE = {
    "label": "Qwen3-0.6B Q4_K_M (Mac smoke)",
    "path": "models/Qwen3-0.6B-Q4_K_M.gguf",
    "sha256": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    "source": ("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/"
               "f2d6f9ca53a254cc379437c49e4b2eb447f779df/Qwen3-0.6B-Q4_K_M.gguf"),
}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}", flush=True)
    try:
        with urlopen(url, timeout=60) as source, temp.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def stage(output, backend, smoke=False, model_filter=None):
    output = output.resolve()
    runtime = output / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    servers = list(runtime.rglob("llama-server"))
    if not servers:
        with TemporaryDirectory(dir=output) as tmp:
            for filename in ARCHIVES[backend]:
                archive = Path(tmp) / filename
                download(f"{RELEASE}/{filename}", archive)
                with tarfile.open(archive, "r:gz") as package:
                    package.extractall(runtime, filter="data")
        servers = list(runtime.rglob("llama-server"))
    if len(servers) != 1:
        raise RuntimeError("Expected exactly one llama-server inside the pinned distribution")
    model_specs = [SMOKE] if smoke else json.loads(Path(__file__).with_name("qwen-models.json").read_text())
    if model_filter and not smoke:
        model_specs = [m for m in model_specs if model_filter.casefold() in m["label"].casefold()]
        if not model_specs:
            raise RuntimeError(f"No model matched --model-filter={model_filter!r}")
    for model in model_specs:
        path = output / model["path"]
        if not path.is_file():
            download(model["source"].replace("/blob/", "/resolve/"), path)
        if checksum(path) != model["sha256"]:
            raise RuntimeError(f"Publisher SHA-256 mismatch for {path.name}")
    manifest = {
        "server": {"path": str(servers[0].relative_to(output)), "sha256": checksum(servers[0])},
        "models": model_specs,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", required=True, choices=sorted(ARCHIVES))
    parser.add_argument("--smoke", action="store_true", help="Use only the pinned 397 MB Qwen model")
    parser.add_argument("--model-filter", default=None, help="Download only models whose label matches")
    args = parser.parse_args()
    print(stage(args.output, args.backend, args.smoke, args.model_filter))


if __name__ == "__main__":
    main()
