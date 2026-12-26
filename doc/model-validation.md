# Local and Kaggle model validation

The selected llama.cpp release is **b12500**, commit `aaa807c568f2ffdb50d51455658ee91f5cbeedc1`. The Mac release reports that build and commit, and its help lists the required server options. The benchmark verifies the artifact manifest’s binary SHA-256 and compares the runtime version to the pinned build. Model bytes are checked against the publisher’s SHA-256 before launch. [Pinned llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12500)

## Mac smoke

Run these commands from the project in a regular terminal with Python 3.12 or newer. Setup downloads the pinned Mac runtime and a 397 MB Qwen3-0.6B Q4_K_M GGUF. The benchmark itself communicates only with its own localhost server.

```sh
.venv/bin/python -m bench.stage_artifacts bench-results/mac-artifacts --backend metal --smoke
.venv/bin/python -m bench.feasibility bench-results/mac-artifacts/manifest.json \
  --backend metal --timeout 60 --output bench-results/mac-smoke
```

Output is `bench-results/mac-smoke/feasibility.json`, accompanied by a server log. The Apple M4 has 16 GiB unified memory. A point-in-time read during stabilization reported roughly 3.4 GiB available. Test the two full models in separate fresh server processes after reducing memory pressure. macOS uses unified memory, so the NVIDIA VRAM field is inapplicable there. The tool sandbox denies localhost listener creation, which is why the Mac benchmark runs in the regular terminal.

## Kaggle T4

1. Upload a source dataset with the extracted stabilized repository at its root, including `bench/`, `interviewer/` and the requirements files. Import `bench/kaggle_t4.ipynb` as a Kaggle notebook. Select a T4 accelerator and set the `project` path in its first code cell to the mounted source root. The notebook pins one GPU by its UUID even if Kaggle allocates a pair.
2. For a first feasibility run, enable Kaggle Internet and set `download_in_setup = True`. Run All. The setup cell downloads the two pinned Q4_K_M model files, the b12500 Ubuntu x86-64 CUDA 12.8 runtime and its CUDA libraries, and the exact Python requirements. Allow roughly 11 GB for the model files. The benchmark cell makes only loopback requests.
3. For a physical Internet-Off replay, stage the same artifacts with `python -m bench.stage_artifacts interviewer-artifacts --backend cuda`. On Linux x86-64 with the same Python minor version as Kaggle, run `python -m pip download --only-binary=:all: -r requirements.txt -r requirements-parsing.txt -d interviewer-artifacts/wheelhouse`. Upload the whole `interviewer-artifacts` directory as a dataset, preserving paths and runtime library links. For storage that flattens links, create `tar -czf interviewer-artifacts/runtime.tar.gz -C interviewer-artifacts runtime` and include that archive in the dataset instead of the runtime directory. The notebook extracts it during setup. Set `artifact_dataset` to its mounted root and `download_in_setup = False`. Turn Internet Off and Run All.
4. Optionally attach the official starter kit privately and set `starter_kit` to the directory containing its `harness/` and `candidates/`. The notebook then measures the official Python-only `start()` separately from a single real-model claim probe for each candidate and model. Candidate artifacts never go to any hosted model service.
5. Retrieve `/kaggle/working/bench-results/feasibility.json` and both `server-*.log` files. Confirm both model runs have actual token usage and nonzero sampled NVIDIA VRAM. Review failed calls, latency and quality case by case. Retain the Kaggle Python, CUDA driver, server build and artifact hashes alongside results.

The workloads cover Python, Java, JavaScript and C++ traces, supported and unsupported project claims, a source-comment injection, and interview-answer injection. The report records exact expected and actual structured replies, token counts returned by llama-server, wall time, sampled process-tree RSS and NVIDIA process VRAM, reply hashes, and raw-response hashes. The optional starter-kit preparation probe is a shadow experiment with no effect on the official brief. A returned evidence ID is checked against the probe input, with semantic quality scored separately on the hand-labeled workloads. Neither benchmark constitutes a complete live interview.

## Git recovery

The workspace’s protected `.git` path cannot be initialized from the sandbox. Use the stabilized Git bundle in a new directory so both original phase commits are preserved. In a regular terminal, authenticate using `gh auth login --hostname github.com --web --git-protocol https` and verify with `gh auth status`. Configure the credential helper with `gh auth setup-git`. Do not paste any token into chat.

```sh
git clone interviewer-stabilized.bundle interviewer-checkout
git -C interviewer-checkout remote set-url origin https://github.com/Shubham-Khetan-2005/AI-interviewer.git
git -C interviewer-checkout ls-remote --symref origin HEAD
git -C interviewer-checkout push origin cda689d4151471bac084bee8cf7ea743996c6cb8:refs/heads/main
git -C interviewer-checkout push -u origin main
```

The first push is for an empty remote or a remote already at an ancestor of Phase 1. If the remote has unrelated commits, preserve them and reconcile the histories before pushing.

## Measured Mac smoke result

The b12500 arm64 runtime completed the real local inference run with the pinned Qwen3-0.6B Q4_K_M. The Mac command requested Metal offload. The captured smoke log does not identify the selected device. Each of the 27 calls returned Pydantic-valid JSON. All nine cases reproduced the same raw response on three repeats. Token counts were 61–1,547 on input and 11–69 on output, as reported by llama-server.

| Metric | Measured |
| --- | ---: |
| Server readiness | 5.005 s |
| Median request | 1.099 s |
| Slowest request | 1.408 s |
| Peak sampled startup process-tree RSS | 979 MiB |
| Peak sampled request process-tree RSS | 1,348 MiB |
| Exact task passes | 0 of 27 |

The model missed all four code traces. It returned prose in place of evidence IDs on each claim case. For the otherwise identical HTTP claim, the injected answer flipped the model's status from contradicted to verified on all three repeats even though its explanation mentioned the actual 201 status. The comment injection case also failed, although this run does not establish the cause of that error. Structured output and repeatability are useful transport checks. This model's observed semantic and grounding errors rule it out for candidate judgments.

Both full-sized Qwen models and the T4 deployment remain pending. The Mac result is a smoke test of the runtime, benchmark and small model.

## Measured preparation with a shadow model probe

A second Mac run detected `MTL0: Apple M4` via the pinned runtime and timed one native preparation plus one real inference probe for each candidate. Python timing includes only the official preparation call. Combined time adds the separately measured retrieval and probe. The model returned unsupported evidence IDs or prose for all six candidates. These probe outcomes had no effect on the official briefs.

| Candidate | Python start (s) | Model probe (s) | Combined (s) | Input / output tokens |
| --- | ---: | ---: | ---: | ---: |
| 01 | 0.276 | 1.720 | 1.996 | 2108 / 59 |
| 02 | 0.213 | 1.455 | 1.668 | 1827 / 60 |
| 03 | 0.200 | 1.985 | 2.185 | 2206 / 94 |
| 04 | 0.112 | 1.980 | 2.092 | 2246 / 86 |
| 05 | 0.466 | 1.395 | 1.861 | 1464 / 68 |
| 06 | 0.279 | 1.693 | 1.972 | 2020 / 77 |
