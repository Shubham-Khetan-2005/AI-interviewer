# AI Technical Interviewer

Offline, evidence-based AI technical interviewer using Python, Tree-sitter, BM25, Git history analysis, Pydantic, and local `Qwen3-8B Q4_K_M` served over IPv4 loopback via `llama.cpp` (`b12500`).

## Submission Links

- **Final submission notebook:** [`notebooks/kaggle_submission.ipynb`](notebooks/kaggle_submission.ipynb)
- **Kaggle offline artifacts bundle:** [AI-Interviewer-Offline-Setup](https://www.kaggle.com/code/shubhamkhetan2005/ai-interviewer-offline-setup) — attach the saved Version 1 notebook output as an input alongside the official starter kit.

## Setup and Pinned Dependencies

- **Python dependencies:** pinned in [`requirements.txt`](requirements.txt) and [`requirements-parsing.txt`](requirements-parsing.txt) (Pydantic, psutil, Tree-sitter grammars).
- **Local model & runtime:** `Qwen3-8B Q4_K_M` pinned by Hugging Face revision and SHA-256 in [`bench/qwen-models.json`](bench/qwen-models.json); `llama.cpp` release `b12500` pinned in [`bench/stage_artifacts.py`](bench/stage_artifacts.py).
- **Local test environment:**
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt -r requirements-parsing.txt pytest
  .venv/bin/python -m pytest -v
  ```

## Offline Artifact Staging and Access

For internet-disabled Kaggle T4 judging, build a self-contained offline bundle containing the tracked source tree (`AI-interviewer/`), pinned Linux `x86_64` wheels (`wheels/`), `llama.cpp` `b12500` CUDA runtime + shared libraries, and `Qwen3-8B-Q4_K_M.gguf` (`artifacts/`):

```bash
python -m bench.stage_offline_bundle offline-bundle --backend cuda --python-version 3.13 --platform ""
```

The staging command above was used on Kaggle's Linux x86_64 Python 3.13 environment with internet enabled. For another environment, stage wheels for its actual Python version. For judging, import the repository submission notebook, attach the saved artifact output and the authorized starter kit, select a T4 GPU and disable internet.

During offline Kaggle execution, [`notebooks/kaggle_submission.ipynb`](notebooks/kaggle_submission.ipynb):
1. Locates the attached starter kit and `offline-bundle` datasets under `/kaggle/input` (no `git clone` or downloads).
2. Installs pinned Python wheels via `pip install --no-index --find-links`.
3. Restricts inference to one Tesla T4 (`CUDA_VISIBLE_DEVICES`), copies `runtime/` from read-only `/kaggle/input` to `/kaggle/working/llama-runtime` with `chmod 0755`, restores missing ELF `SONAME` `.so` symlinks via `readelf -d`, verifies SHA-256 checksums, and starts `llama-server` on `127.0.0.1` (skipped when `HARNESS_RANK_RUNS` is set).

## Seven-Method Interface

`Copilot` in [`interviewer/copilot.py`](interviewer/copilot.py) implements the official starter-kit contract:

- `start(resume, repos, job_description, build_results, mode)` — parses repositories, verifies claims, builds evidence-grounded project overviews, precomputes the question bank, and returns the interviewer brief (600s limit).
- `suggest()` — proposes the next non-redundant, code-grounded question or ends `ai_only` mode when sufficient evidence is collected (20s limit, 10-question shared budget).
- `asked(question)` — records the actual question asked (suggested, edited, or custom) and updates targeted mechanism coverage (20s limit).
- `record(candidate_answer)` — evaluates claims against retrieved repository snippets and conversation history, returning evidence-backed feedback (20s limit).
- `notes()` — returns `verified`, `contradicted`, and `unclear` live notes with conversation and source citations (20s limit).
- `report()` — produces conservative authorship verdicts (`Author`, `Not Author`, `Inconclusive`), 1–4 skill levels, and JD `job_fit` scores (20s limit).
- `rank(job_description, reports)` — deterministically ranks candidates evaluated on the same job description with explicit uncertainty bounds (600s limit).

## Execution and Validation

- **Final Kaggle submission notebook:** [`notebooks/kaggle_submission.ipynb`](notebooks/kaggle_submission.ipynb) — ends with `run(Copilot(model=client, llm_timeout_seconds=14.0))` so the harness injects `HARNESS_CANDIDATE`, `HARNESS_SCRIPT`, `HARNESS_MODE`, `HARNESS_OUT`, and `HARNESS_RANK_RUNS` externally.
- **Development T4 benchmark notebook:** [`bench/kaggle_interview_t4.ipynb`](bench/kaggle_interview_t4.ipynb).
- **Consolidated 6-candidate validator:** `python -m bench.validate_submission --starter-kit <starter-kit-dir> --manifest <manifest.json> --backend cuda`.
