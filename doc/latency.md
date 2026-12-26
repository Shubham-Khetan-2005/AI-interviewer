# Phase 0 and 1 latency measurements

Apple M4, 16 GB unified memory, Python 3.13.4 and Git 2.49.0. Measured the official `start()` path three times per starter-kit candidate in one process. Checkout and harness validation were outside the timed interval. Time includes creating the copilot and preparing the brief. The sandbox blocked process-tree enumeration, so the memory readings are sampled Python-process RSS. The Tree-sitter wheels were unavailable, so Python AST fallback and manifest scanning were active.

| Starter-kit candidate | Median start (s) | Slowest start (s) | Peak Python RSS (MiB) | Indexed chunks |
| --- | ---: | ---: | ---: | ---: |
| 01 | 0.199 | 0.208 | 37.0 | 30 |
| 02 | 0.145 | 0.148 | 38.1 | 0 |
| 03 | 0.162 | 0.164 | 38.8 | 43 |
| 04 | 0.095 | 0.150 | 38.9 | 18 |
| 05 | 0.117 | 0.122 | 36.1 | 2 |
| 06 | 0.156 | 0.170 | 36.1 | 2 |

Every candidate's three briefs produced the same serialized hash. The official validator reported zero problems and zero warnings across 18 briefs. These are format and reference checks. Across the six official samples this run verified three narrow claims, which illustrates limited coverage under fallback. Candidate 02's Java projects produced zero indexed chunks in fallback mode.

T4 measurements, llama.cpp structured-output quality, actual model reproducibility, complete multi-language preparation performance, suggestion latency, and ranking latency are pending. No VRAM measurement was taken locally.
