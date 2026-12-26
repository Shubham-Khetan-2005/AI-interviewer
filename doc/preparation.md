# Preparation baseline

`interviewer.copilot.Copilot.start` takes the official five arguments and returns the official brief. After a successful call, `Copilot.preparation` holds the structured snapshot for the next phase.

1. Read the organizer-supplied resume text and job description. Extract project headings, links, claims, and required or preferred requirements.
2. Match projects to exact repository links, then to an unambiguous name when the project has no link. Keep unmatched projects in the brief and scan every supplied repository, including unlisted repositories.
3. Read UTF-8 source blobs committed on `main`, then collect syntax spans, definitions, imports, identifiers, and source citations. Retain each code span under a stable ID derived from the repository name, path, line range, and bytes represented by the chunk.
4. Build a BM25 index over paths, language, symbols, and identifiers. Read Git commit IDs, anonymous contributor groups, and path-level additions and deletions. Summarize supplied build and run exit codes and diagnostics.
5. Check narrowly scoped artifact claims. Keep broader claims open when they require runtime, attribution, deployment, or semantic evidence. Order projects by job-relevant source signals. Build a short brief and a topic plan for the four official areas.
6. Return real code, commit, build, resume, and job-description references in the starter-kit format. The internal snapshot also exposes the ranked requirements, full index, source text, Git and build details, and coverage warnings.

Install `requirements-dev.txt` and run `python -m pytest -q -ra` with the official files at `starter-kit/`. Run `python -m bench.preparation starter-kit` for the full parser path. Pass `--allow-python-fallback` to that benchmark if Tree-sitter is unavailable. This explicit development mode uses Python's AST for Python files and still processes manifests, Git history, and build artifacts across all repositories.

## Decisions and observable signals

| Rule | Raw signal and threshold | Result and origin |
| --- | --- | --- |
| Project matching | Exact host and path for an HTTPS or HTTP link after normalizing a trailing slash or `.git`. With no link, exact alphanumeric name. One unambiguous candidate and claimant. | Store the matched repo and the match rule. The starter-kit resume links are the strongest available identifier. |
| Relevance | Retrieval uses BM25 with `k1=1.2`, `b=0.75`, and up to sixteen hits per requirement and project. Keep the first hit with at least one technical search term and any applicable language or file constraint. Store the actual terms, score, and citation. | Sort lexicographically by counts of required, unspecified, then preferred matches. Ties follow resume order. This baseline gives mandatory job requirements priority and treats overlap as a topic signal. |
| Claims | A direct language, import, build-artifact, or exact test-run match. A failed status can contradict an explicit claim about the supplied execution. | Other claims stay `unverifiable`. Rules are deliberately scoped to observations the evidence can support. |
| Git coverage | Up to 100 commits. A source-changing commit has a retained source diff with textual additions or deletions. Contributor counts group case-insensitive recorded author emails without returning those addresses. | Use diffs to locate topics. These are engineering heuristics for coverage and have no role in author classification. |
| Source budget | At most 1,500 accepted files and 12 MiB of decoded source per repo. Maximum 256 KiB per file. Source and Git work use a shared nine-minute deadline, with individual Git reads capped at 15 seconds. | Record coverage warnings on truncation. These are uncalibrated engineering limits to bound work. |
| Chunk and question budget | 60 lines per chunk with syntax boundaries where available. Reserve secondary-project slots while keeping job-fit topics inside the 10-slot plan. | These are engineering defaults. The problem statement sets the hard 10-question limit for the live engine. |

## Baseline limitations

- Extraction assumes a reasonably structured text resume and job description. Projects without a recognizable heading or known link, unusual formatting, and requirements written in long prose can be missed.
- The human-facing overview identifies concrete source locations. Compound claims, system behavior, performance, and design intent often remain unresolved. Lexical relevance can miss synonyms or find unrelated keyword overlap.
- The source scanner expects the organizer's normal clones. A missing `main` triggers internal indexing of committed `HEAD`, or the working tree when Git history is unavailable. The official brief omits those source citations. Commit history summarizes text diffs. Renames, merge-specific details, contributor aliases, and work outside Git need more evidence.
- Raw candidate-controlled source and quoted artifacts remain data. Preparation performs no inference and runs no candidate code or supplied build commands. Later prompt construction and response validation still need dedicated adversarial tests. Exact code and build references alone establish that an artifact exists.
- The repository deadline covers scanning and parsing. Worst-case workload, global memory limits, and the end-to-end 10-minute requirement still need validation with larger and adversarial inputs.
- Phase 2 can reuse `Preparation.index` and `Preparation.evidence_by_id`, with the ordered `Brief.plan` as a starting point. Count actual `asked()` calls, retain the current question and citation context, and make interview state candidate-scoped.
