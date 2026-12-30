"""Conservative claim checks and job relevance from code and supplied artifacts."""
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from .builds import BuildSummary
from .contracts import BuildRef, ClaimCheck, Code, TextRef
from .inputs import Requirement
from .retrieval import Retriever, tokens
from .syntax import CodeChunk


@dataclass(frozen=True)
class RequirementMatch:
    requirement: Requirement
    raw_terms: tuple[str, ...]
    bm25_score: float | None
    evidence: Code


def _paths(chunks, name):
    return next((chunk for chunk in chunks if PurePosixPath(chunk.citation.path).name == name), None)


def _is_test(path: str) -> bool:
    posix = PurePosixPath(path)
    return "test" in posix.name.casefold() or any(part in {"tests", "test"} for part in posix.parts[:-1])


def _non_import_text(chunk: CodeChunk) -> str:
    """Return chunk text excluding package and import declarations so imports alone cannot prove functionality."""
    kept: list[str] = []
    for line in chunk.text.splitlines():
        stripped = line.strip()
        if re.match(r"^(?:package\s+|import\s+|from\s+\S+\s+import\s+)", stripped):
            continue
        kept.append(line)
    return "\n".join(kept)


def _has_implementation_symbol(chunk: CodeChunk) -> bool:
    return any(symbol.kind != "import" for symbol in chunk.symbols)


def _imports(chunks, module):
    return next((chunk for chunk in chunks if any(
        symbol.kind == "import" and (symbol.name.casefold() == module or
                                     symbol.name.casefold().startswith(module + "."))
        and chunk.citation.start_line <= symbol.start_line <= chunk.citation.end_line
        for symbol in chunk.symbols
    )), None)


def check_claim(quote: str, chunks: list[CodeChunk], build: BuildSummary | None) -> ClaimCheck:
    brief = ClaimCheck(
        claim=re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", " ".join(quote.split())),
        evidence=[TextRef(type="resume", quote=quote)],
        reason="The complete claim needs more specific implementation or interview evidence.",
    )
    normalized = brief.claim.rstrip(".").casefold()
    proof = None
    simple_language = re.fullmatch(r"(?:written|implemented|built) in (python|java|javascript|typescript|go|rust|c\+\+|c)", normalized)
    simple_import = re.fullmatch(r"(?:uses|imports) `?([a-z_]\w*(?:\.[a-z_]\w*)*)`?", normalized)
    test_count = re.fullmatch(r"(\d+) unit tests written with unittest", normalized)
    if simple_language:
        language = simple_language[1].replace("c++", "cpp")
        proof = next((chunk for chunk in chunks if chunk.language == language and chunk.symbols), None)
    elif normalized in {"packaged with docker", "includes a dockerfile"}:
        docker = _paths(chunks, "Dockerfile")
        if docker and re.search(r"(?im)^\s*FROM\s+\S+", docker.text):
            proof = docker
    elif simple_import:
        proof = _imports(chunks, simple_import[1])
    elif test_count and build and build.input.run_exit_code == 0:
        test_chunks = [chunk for chunk in chunks if "test" in PurePosixPath(chunk.citation.path).name]
        proof = _imports(test_chunks, "unittest")
        count_line = re.search(r"(?m)^Ran (\d+) tests? in [0-9.]+s\s*$", build.run_output)
        if proof and count_line and int(count_line[1]) == int(test_count[1]):
            brief.evidence.append(BuildRef(repo=build.input.repo, quote=count_line[0].strip()))
        else:
            proof = None
    if proof:
        brief.status = "verified"
        brief.reason = "The cited implementation supports the artifact claim."
        brief.evidence.append(proof.citation)
    elif normalized in {"the supplied build passes", "the supplied run passes"} and build:
        run_claim = normalized == "the supplied run passes"
        status_code = build.input.run_exit_code if run_claim else build.input.build_exit_code
        # A log conclusion speaks only to the specific supplied run or build.
        if status_code is not None:
            brief.status = "verified" if status_code == 0 else "contradicted"
            brief.reason = "The supplied exit code resolves this statement about that execution."
            brief.evidence.append(BuildRef(repo=build.input.repo))
    return brief


TEST_COUNT_CLAIM = re.compile(r"\b(\d+) (?:unit and API |unit |API |unittest )?tests\b", re.I)
TEST_SUMMARIES = (
    re.compile(r"(?m)^Ran (\d+) tests? in [0-9.]+s[ \t]*$"),
    re.compile(r"(?m)^# tests (\d+)[ \t]*$"),
    re.compile(r"(?m)^(\d+) passed, 0 failed[ \t]*$"),
)


def _test_run_fact(quote, claim, chunks, build):
    if not build or build.input.run_exit_code != 0:
        return None
    count = TEST_COUNT_CLAIM.search(claim)
    if not count:
        return None
    matches = [match for pattern in TEST_SUMMARIES for match in pattern.finditer(build.run_output)]
    if len(matches) != 1 or int(matches[0][1]) != int(count[1]):
        return None
    if matches[0][0].startswith("# tests") and not re.search(
        rf"(?m)^# pass {int(count[1])}[ \t]*$", build.run_output,
    ):
        return None
    anchor = next((chunk for chunk in chunks if
                   any(part in {"tests", "test"} for part in PurePosixPath(chunk.citation.path).parts[:-1])
                   and any(
                       symbol.name.casefold().startswith("test") and symbol.kind != "import"
                       for symbol in chunk.symbols
                   )), None)
    if not anchor:
        return None
    return ClaimCheck(
        claim=f"The supplied run reports {int(count[1])} tests.",
        status="verified", reason="The supplied successful run reports the count and the repository has test code.",
        evidence=[TextRef(type="resume", quote=quote), anchor.citation,
                  BuildRef(repo=build.input.repo, quote=matches[0][0].strip())],
    )


def check_claims(quotes: list[str], chunks: list[CodeChunk], build: BuildSummary | None) -> list[ClaimCheck]:
    checks = []
    observed = set()
    languages = {"python": "python", "java": "java", "javascript": "javascript",
                 "typescript": "typescript", "go": "go", "rust": "rust", "c++": "cpp"}
    for quote in quotes:
        check = check_claim(quote, chunks, build)
        checks.append(check)
        if check.status != "unverifiable":
            continue
        # Report narrow corroboration as a separate artifact claim, retaining the original claim.
        run_fact = _test_run_fact(quote, check.claim, chunks, build)
        if run_fact and run_fact.claim not in observed:
            observed.add(run_fact.claim)
            checks.append(run_fact)
        language = re.search(
            r"\b(?:built|wrote|implemented)\b[^.;]{0,130}?\bin (?:plain )?"
            r"(python|javascript|typescript|java|rust|go|c\+\+)(?=\d|\b|[ .,;()]|$)",
            check.claim, re.IGNORECASE,
        )
        facts = []
        sql_claim = check.claim.casefold()
        for phrase, feature, statement in (
            ("foreign key", "foreign_key", "The schema declares a foreign key."),
            ("composite index", "composite_index", "The schema declares an index over multiple columns."),
        ):
            if phrase not in sql_claim or "schema" not in sql_claim:
                continue
            if re.search(r"\b(?:no|without|removed|missing|lacks?|omits?|dropped|does not (?:have|use))\b[^.;]{0,32}" + phrase, sql_claim):
                continue
            matching = next(((chunk, symbol) for chunk in chunks for symbol in chunk.symbols if
                             symbol.kind == "sql_feature" and symbol.name == feature
                             and chunk.citation.start_line <= symbol.start_line <= symbol.end_line <= chunk.citation.end_line),
                            None)
            if matching:
                chunk, symbol = matching
                facts.append((statement, chunk.citation.model_copy(update={
                    "start_line": symbol.start_line, "end_line": symbol.end_line,
                })))
        if language:
            expected = languages[language[1].casefold()]
            anchor = next((chunk for chunk in chunks if chunk.language == expected
                           and any(symbol.kind != "import" for symbol in chunk.symbols)), None)
            if anchor:
                facts.append((f"The repository contains {language[1]} implementation code.", anchor.citation))
        if re.match(r"packaged with docker\b", check.claim, re.IGNORECASE):
            docker = _paths(chunks, "Dockerfile")
            if docker and re.search(r"(?im)^\s*FROM\s+\S+", docker.text):
                facts.append(("The repository contains a Dockerfile with a base image.", docker.citation))
        if re.search(r"\b(?:paise|cents|integer\s+(?:money|currency|prices?)|minor\s+units)\b", check.claim, re.IGNORECASE):
            money_chunk = next(
                (
                    c for c in chunks
                    if not _is_test(c.citation.path)
                    and _has_implementation_symbol(c)
                    and re.search(
                        r"(?:\b(?:int|long|Integer|Long|i32|i64|u32|u64|int64)\s+\w*(?:paise|cents)\w*\b"
                        r"|\b\w*(?:paise|cents)\w*\s*:\s*int\b"
                        r"|\b\w*(?:paise|cents)\w*\s*[/%]\s*100\b)",
                        _non_import_text(c),
                        re.IGNORECASE,
                    )
                ),
                None,
            )
            if money_chunk:
                facts.append(("The repository stores monetary values in integer minor units.", money_chunk.citation))
        if re.search(r"\b(?:http|rest|api\s+server|endpoints?)\b", check.claim, re.IGNORECASE):
            http_chunk = next(
                (
                    c for c in chunks
                    if not _is_test(c.citation.path)
                    and _has_implementation_symbol(c)
                    and re.search(
                        r"\b(?:HttpServer\.create|ThreadingHTTPServer|BaseHTTPRequestHandler|createServer|FastAPI\(|Flask\()\b",
                        _non_import_text(c),
                    )
                ),
                None,
            )
            if http_chunk:
                facts.append(("The repository implements an HTTP server or endpoint handler.", http_chunk.citation))
        if re.search(r"\b(?:jsonl|append-only)\b", check.claim, re.IGNORECASE):
            jsonl_chunk = next(
                (
                    c for c in chunks
                    if not _is_test(c.citation.path)
                    and _has_implementation_symbol(c)
                    and re.search(r"(?:\.jsonl|open\([^)]*['\"]a['\"]|write\(|append\()", _non_import_text(c), re.IGNORECASE)
                ),
                None,
            )
            if jsonl_chunk:
                facts.append(("The repository persists records using file/JSONL storage.", jsonl_chunk.citation))
        if re.search(r"\bsqlite\b", check.claim, re.IGNORECASE):
            sql_chunk = next(
                (
                    c for c in chunks
                    if not _is_test(c.citation.path)
                    and _has_implementation_symbol(c)
                    and re.search(r"\b(?:sqlite3\.connect|CREATE\s+TABLE)\b", _non_import_text(c), re.IGNORECASE)
                ),
                None,
            )
            if sql_chunk:
                facts.append(("The repository uses SQLite / SQL table storage.", sql_chunk.citation))
        for statement, citation in facts:
            if statement.casefold() in observed:
                continue
            observed.add(statement.casefold())
            checks.append(ClaimCheck(
                claim=statement, status="verified",
                reason="This is the independently checkable portion of the broader resume claim.",
                evidence=[TextRef(type="resume", quote=quote), citation],
            ))
    return checks


LANG_TERMS = {"python", "java", "javascript", "typescript", "rust", "go", "c", "cpp"}
ALIASES = {
    "rest": {"httpserver", "httprequest", "basehttprequesthandler", "threadinghttpserver", "endpoint", "endpoints", "router", "fastapi", "flask", "createserver"},
    "sql": {"sql", "sqlite3", "sqlite", "postgresql", "jdbc"},
    "docker": {"dockerfile"},
    "node": {"node", "createserver"},
    "testing": {"test", "unittest", "pytest", "junit", "assert"},
    "redis": {"redis"},
    "storage": {"fsync", "wal", "compaction"},
    "data structures": {"hashmap", "hashtable", "unordered_map", "heap", "tombstone", "tombstones", "rehash", "linkedlist", "deque"},
    "data quality": {"validate", "validation", "duplicate", "malformed", "missing"},
    "data consistency": {"transaction", "rollback", "atomic", "concurrent", "lock"},
    "object-oriented programming": {"class", "interface"},
    "linux": {"makefile", "cmakelists", "fsync", "unistd"},
    "c++17": {"cpp"},
    "c++": {"cpp"},
    "html and css": {"html", "css"},
}
GENERIC = {"a", "an", "the", "to", "of", "and", "or", "in", "you", "with",
           "can", "for", "at", "own", "work", "experience", "using", "use", "api",
           "good", "able", "have", "technical", "skills", "basic", "data", "object",
           "clear", "code", "write", "programming", "structures", "simple", "js", "example", "finding",
           "fixing", "bug", "involved", "including", "written", "another", "role"}


def relevance(requirements: list[Requirement], repo: str, index: Retriever) -> list[RequirementMatch]:
    matches = []
    for requirement in requirements:
        label = requirement.label.casefold()
        vocabulary = tokens(label) - GENERIC
        for phrase, aliases in ALIASES.items():
            if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", label):
                vocabulary.update(alias.casefold() for alias in aliases)
        if not vocabulary:
            continue
        for chunk, score in index.search(" ".join(sorted(vocabulary)), repo=repo, limit=16):
            path = PurePosixPath(chunk.citation.path)
            is_test = "test" in path.name.casefold() or any(part in {"test", "tests"} for part in path.parts[:-1])
            if label in LANG_TERMS | {"c++17", "c++", "node.js"} and is_test:
                continue
            if label == "node.js" and not (
                {"createserver", "node"} & tokens(" ".join(symbol.name for symbol in chunk.symbols))
                or "createserver" in tokens(" ".join(chunk.identifiers))
            ):
                continue
            if label in LANG_TERMS and (chunk.language != label or not chunk.symbols):
                continue
            if label in {"c++17", "c++"} and (chunk.language != "cpp" or not chunk.symbols):
                continue
            if label == "docker" and PurePosixPath(chunk.citation.path).name != "Dockerfile":
                continue
            if (label.startswith("test") or "automated testing" in label) and not (
                chunk.language != "manifest" and (
                    any(symbol.name.casefold().startswith("test") for symbol in chunk.symbols)
                    or {"assert", "unittest", "junit", "pytest"} & tokens(" ".join(chunk.identifiers))
                )
            ):
                continue
            actual = tuple(sorted(vocabulary & tokens(chunk.keywords)))
            if actual:
                matches.append(RequirementMatch(requirement, actual, score, chunk.citation))
                break
    return matches
