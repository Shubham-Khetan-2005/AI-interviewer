"""Stage a self-contained offline bundle (code, wheels, Qwen3-8B, llama.cpp CUDA runtime) for Kaggle."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .stage_artifacts import RELEASE, stage


def copy_source_tree(repo_root: Path, dest: Path) -> str:
    """Copy clean tracked project source into dest/AI-interviewer without runtime caches or starter-kit."""
    target = dest / "AI-interviewer"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    commit_sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    archive_bytes = subprocess.check_output(["git", "-C", str(repo_root), "archive", "--format=tar", "HEAD"])
    proc = subprocess.run(["tar", "-x", "-C", str(target)], input=archive_bytes, check=True)
    assert proc.returncode == 0
    for exclude in ("starter-kit", "bench-results", "offline-bundle", ".venv"):
        sub = target / exclude
        if sub.exists():
            shutil.rmtree(sub)
    return commit_sha


def download_wheels(repo_root: Path, wheels_dir: Path, python_version: str | None = None, platform: str | None = None) -> list[str]:
    """Download pinned Python wheels for offline installation."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "pip", "download",
        "--dest", str(wheels_dir),
        "-r", str(repo_root / "requirements.txt"),
        "-r", str(repo_root / "requirements-parsing.txt"),
    ]
    if platform or python_version:
        cmd.extend(["--only-binary=:all:"])
    if platform:
        cmd.extend(["--platform", platform])
    if python_version:
        cmd.extend(["--python-version", python_version])
    subprocess.run(cmd, check=True)
    return sorted(p.name for p in wheels_dir.glob("*.whl"))


def build_offline_bundle(
    output: Path,
    *,
    repo_root: Path,
    backend: str = "cuda",
    skip_wheels: bool = False,
    skip_artifacts: bool = False,
    python_version: str | None = "3.11",
    platform: str | None = "manylinux_2_17_x86_64",
) -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    commit_sha = copy_source_tree(repo_root, output)
    wheels: list[str] = []
    if not skip_wheels:
        wheels = download_wheels(repo_root, output / "wheels", python_version=python_version, platform=platform)
    manifest_rel: str | None = None
    if not skip_artifacts:
        manifest_path = stage(output / "artifacts", backend=backend, smoke=False, model_filter="Qwen3-8B")
        manifest_rel = str(manifest_path.relative_to(output))
    bundle_meta = {
        "commit_sha": commit_sha,
        "backend": backend,
        "llama_cpp_release": RELEASE,
        "model_filter": "Qwen3-8B",
        "artifacts_manifest": manifest_rel,
        "wheels_count": len(wheels),
        "wheels": wheels,
    }
    meta_path = output / "bundle_manifest.json"
    meta_path.write_text(json.dumps(bundle_meta, indent=2) + "\n")
    return meta_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="Output directory for the Kaggle offline dataset")
    parser.add_argument("--backend", choices=["cuda", "metal"], default="cuda")
    parser.add_argument("--python-version", default="3.11", help="Target Python version for Kaggle wheels (e.g. 3.11 or 3.10)")
    parser.add_argument("--platform", default="manylinux_2_17_x86_64", help="Target wheel platform for Kaggle Linux x86_64")
    parser.add_argument("--skip-wheels", action="store_true")
    parser.add_argument("--skip-artifacts", action="store_true")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    meta = build_offline_bundle(
        args.output,
        repo_root=repo_root,
        backend=args.backend,
        skip_wheels=args.skip_wheels,
        skip_artifacts=args.skip_artifacts,
        python_version=args.python_version or None,
        platform=args.platform or None,
    )
    print(meta)


if __name__ == "__main__":
    main()
