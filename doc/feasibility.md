# Phase 0 feasibility

Use Python 3.13 for the local baseline. Create an environment with `python3 -m venv .venv`, install with `.venv/bin/python -m pip install -r requirements-dev.txt`, and run `.venv/bin/python -m pytest`.

The official starter kit defines a path-based `start` and a strict brief and evidence contract. Its text resume is the extraction source. Its normal clones and supplied build artifacts are read-only. The benchmark notebook is a development notebook. The final submission notebook needs the seven implemented methods and the official harness entry point.

## Model comparison

Compare text-only Q4_K_M Qwen3-8B and Qwen3.5-9B on the same single T4. Use a CUDA llama.cpp build with both architectures and structured chat support. Preserve the release/commit, required shared libraries, package versions, and model revisions with the artifact dataset. The runner checks exact binary and GGUF SHA-256 values before launch.

The manifest is a JSON object with a `server` object containing `path` and `sha256`, and a `models` array of objects containing `label`, `path`, and `sha256`. Paths are relative to the manifest or absolute. On Kaggle, use the server path relative to the dataset, beginning with `runtime/`. Put the two model files at the paths in `bench/qwen-models.json`. That file pins the upstream model revisions and expected GGUF digests. Attach a wheelhouse for the target Python version and Linux architecture. The notebook copies the runtime to executable storage. Locally, run `python -m bench.feasibility path/to/manifest.json --layers 0` for CPU inference. Use GPU layers on T4. The notebook has the two dataset locations as configuration.

The smoke workload checks constrained JSON, exact answers to three Python traces, and three repeats per trace. The report records cold startup, wall time per call, sampled process-tree RSS and sampled process VRAM. RSS can count shared pages twice. Peaks can fall between samples. The smoke cases are smaller than real interview calls, whose latency and quality still require separate measurement.

The development machine is an Apple M4 with 16 GB unified memory and no NVIDIA GPU. The llama.cpp/GGUF comparison and T4 measurements remain pending. Local protocol tests use a test transport because the sandbox blocks loopback binding.

Server API references [llama.cpp server source](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-common.cpp) and [Qwen thinking-mode issue](https://github.com/ggml-org/llama.cpp/issues/20833).
