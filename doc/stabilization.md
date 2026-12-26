# Phase 0–1 stabilization

PyPI DNS is blocked in the tool sandbox. The pinned wheels downloaded from a regular Mac terminal installed cleanly from the local wheelhouse. Native tests and benchmarks used CPython 3.13.4, Tree-sitter 0.25.2, and tree-sitter-language-pack 0.10.0. `pip check` reported no broken requirements.

## Official sample preparation

All six candidates have two supplied repositories, two resume projects, seven extracted resume claims and six job requirements. Times are the median and maximum of three official `start()` calls. RSS is the maximum sampled Python-process RSS in those calls because the sandbox blocks child enumeration. Cloning and evidence validation take place outside the timed interval. Excluded entries are reported separately from unsupported extensions, which include documents and fixture data. Partially parsed files keep usable syntax spans.

| Candidate | Files parsed cleanly | Recovered / failed | Unsupported / excluded | Indexed chunks | Verified / contradicted / unclear | Median / max seconds | RSS MiB | Validator problems / warnings |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 36 | 0 | 3 / 2 | 57 | 2 / 0 / 7 | 0.231 / 0.238 | 42.4 | 0 / 0 |
| 02 | 29 | 0 | 4 / 2 | 52 | 2 / 0 / 7 | 0.179 / 0.185 | 44.0 | 0 / 0 |
| 03 | 28 | parceltrack/schema.sql | 4 / 2 | 44 | 3 / 0 / 7 | 0.185 / 0.185 | 45.0 | 0 / 0 |
| 04 | 15 | 0 | 4 / 3 | 18 | 2 / 0 / 7 | 0.109 / 0.111 | 45.1 | 0 / 0 |
| 05 | 20 | 0 | 6 / 2 | 37 | 0 / 0 / 7 | 0.143 / 0.152 | 45.1 | 0 / 0 |
| 06 | 23 | 0 | 8 / 2 | 37 | 0 / 0 / 7 | 0.165 / 0.169 | 48.1 | 0 / 0 |

Each candidate had one unique brief hash across three trials. The SQLite schema recovered from syntax errors where the grammar rejects SQLite’s `AUTOINCREMENT` keyword. Its foreign-reference and index nodes were available and checked independently. All eligible Java, JavaScript, C++, Python, Bash, HTML and CSS files in the samples parsed cleanly.

## Job requirements and relevance order

The first four requirements for each candidate are required, and the last two are preferred. IDs in parentheses show the lexical evidence matches used in ranking. A match is a topic signal.

| Candidate | Requirements in source order | Ranked projects and evidence matches |
| --- | --- | --- |
| 01 | R1 SQL, R2 Python, R3 ETL pipelines, R4 Data quality, R5 Relational databases, R6 Scheduling or automation | selfchat (R2, R4) → Tlawng Raft (no match) |
| 02 | R1 Java, R2 Object-oriented programming, R3 REST basics, R4 Testing, R5 Git in a team, R6 SQL basics | Campus Eats (R1, R2, R3, R4) → Splitkar (R1, R4) |
| 03 | R1 Python, R2 REST APIs, R3 SQL, R4 Testing, R5 Data consistency or concurrency debugging, R6 Written technical communication | Parcel Tracker (R1, R2, R3, R4) → Roomsplit (R1, R4) |
| 04 | R1 Python, R2 REST APIs, R3 Docker, R4 Testing, R5 Redis, R6 PostgreSQL | Jotter API (R1, R2, R3, R4) → logtally (R1, R4) |
| 05 | R1 JavaScript, R2 Node.js, R3 HTML and CSS, R4 REST, R5 Automated testing, R6 Git | SprintBoard (R1, R2, R3, R4, R5) → timetable-ics (R1, R5) |
| 06 | R1 C++17, R2 Data structures, R3 Linux, R4 Debugging, R5 Storage, R6 Testing and measurement | emberkv (R1, R2, R3, R5, R6) → pagesim (R1, R2, R3) |

## Before and after

| Candidate | Phase 1 fallback chunks | Original Phase 1 with native parser, chunks / verified | Stabilized native, chunks / verified |
| --- | ---: | ---: | ---: |
| 01 | 30 | 57 / 1 | 57 / 2 |
| 02 | 0 | 52 / 1 | 52 / 2 |
| 03 | 43 | 44 / 1 | 44 / 3 |
| 04 | 18 | 18 / 2 | 18 / 2 |
| 05 | 2 | 37 / 0 | 37 / 0 |
| 06 | 2 | 37 / 0 | 37 / 0 |

The old run verified three narrow facts with Python fallback and five with the native parser. Claim checks originally recognized a few short phrasings, while most resumes combine features, runtime results, and attribution in one sentence. Stabilization corroborates nine independently checkable facts. The 42 original compound claims remain open. A test count drawn from a successful supplied run does not establish who wrote the tests. An absent artifact or failed build does not establish dishonesty.

## Semantic spot checks

- **Campus Eats** ranked above Splitkar for the Java role. Searching for refunds and debits put `PaymentService.java` first. Searching for HTTP routing put `ApiServer.java` first. The greedy-settlement query found the implementation in `Ledger.java` at rank two, after a test. The HTTP implementation is relevant to REST. The class-related evidence still needs a live design probe.
- **Parcel Tracker** ranked above Roomsplit. The query for a foreign key and composite index previously returned `tests/test_store.py`, `parceltrack/tracking.py`, and `parceltrack/validate.py` in the top three. With SQL AST keywords and structural features, `parceltrack/schema.sql` ranks first. The schema has a foreign-key reference and a multi-column index. It does not establish how the application decides the latest status. The status query put a test before the production query in `store.py`.
- **Jotter API** returned no hits for Redis caching or JWT authentication in the manual query. The supplied evidence leaves the claims about deployment, coverage, caching, and authentication open. A Dockerfile proves a packaging artifact exists.
- **EmberKV and PageSim** returned the WAL implementation for a checksum/replay query and `lru.cpp` for the LRU data-structure query. A citation to recovery code cannot support the benchmark throughput claim.
- **SprintBoard** returned `public/js/app.js` first for optimistic drag and rollback. It is a useful follow-up anchor. The lexical result alone leaves rollback on every rejected move open.

## Example brief excerpts

- **Python, Candidate 03.** Parcel Tracker precedes Roomsplit. Its supplied build succeeded. The brief confirms a foreign-key reference at `parceltrack/schema.sql:14` and a multi-column index at `parceltrack/schema.sql:22`. Its REST topic cites `parceltrack/server.py:1–50`. The original claim about schema design, subqueries, and derived status remains unclear.
- **Java, Candidate 02.** Campus Eats precedes Splitkar. Its supplied build succeeded. The brief confirms Java implementation code and a supplied run reporting 52 tests, with a test source citation and the log line `52 passed, 0 failed`. Its REST topic cites `src/campuseats/http/ApiServer.java:1–45`. The broader custom-runner and authorship claim remains unclear.

The official starter kit guarantees normal clones with `main` and checks citations against that ref. We resolve `main` once and read its commit snapshot. For nonstandard inputs, the engine reads committed `HEAD` when `main` is absent, or scans ordinary files when Git history is unavailable. Those files are searchable internally. The official brief withholds code and commit citations that cannot resolve against `main`.

The audit is a sample-level manual check. Lexical paraphrases, placeholder files, incomplete test logs, large repositories, native grammar recovery, and the distinction between project implementation and personal ownership remain material risks. Runtime checks and interview evidence are needed to resolve the open claims.
