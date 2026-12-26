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
        language = re.search(
            r"\b(?:built|wrote|implemented)\b[^.;]{0,130}?\bin (?:plain )?"
            r"(python|javascript|typescript|java|rust|go|c\+\+)(?=\d|\b|[ .,;()]|$)",
            check.claim, re.IGNORECASE,
        )
        facts = []
        if language:
            expected = languages[language[1].casefold()]
            anchor = next((chunk for chunk in chunks if chunk.language == expected
                           and any(symbol.kind != "import" for symbol in chunk.symbols)), None)
            if anchor:
                facts.append((f"The repository contains {language[1]} implementation code.", anchor))
        if re.match(r"packaged with docker\b", check.claim, re.IGNORECASE):
            docker = _paths(chunks, "Dockerfile")
            if docker and re.search(r"(?im)^\s*FROM\s+\S+", docker.text):
                facts.append(("The repository contains a Dockerfile with a base image.", docker))
        for statement, chunk in facts:
            if statement.casefold() in observed:
                continue
            observed.add(statement.casefold())
            checks.append(ClaimCheck(
                claim=statement, status="verified",
                reason="This is the independently checkable portion of the broader resume claim.",
                evidence=[TextRef(type="resume", quote=quote), chunk.citation],
            ))
    return checks


LANG_TERMS = {"python", "java", "javascript", "typescript", "rust", "go", "c", "cpp"}
ALIASES = {
    "rest": {"http", "httpserver", "httprequest", "endpoint", "endpoints", "router", "fastapi", "flask"},
    "sql": {"sql", "sqlite3", "sqlite", "postgresql", "jdbc"},
    "docker": {"dockerfile"},
    "node": {"node", "package", "createServer"},
    "testing": {"test", "unittest", "pytest", "junit", "assert"},
    "redis": {"redis"},
    "storage": {"fsync", "wal", "compaction"},
    "data structures": {"hashmap", "hashtable", "heap", "tombstone", "hash"},
    "c++17": {"cpp"},
    "c++": {"cpp"},
    "html and css": {"html", "css"},
}
GENERIC = {"a", "an", "the", "to", "of", "and", "or", "in", "you", "with",
           "can", "for", "at", "own", "work", "experience", "using", "use", "api",
           "good", "able", "have", "technical", "skills", "basic"}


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
        for chunk, score in index.search(" ".join(sorted(vocabulary)), repo=repo, limit=8):
            if label in LANG_TERMS and (chunk.language != label or not chunk.symbols):
                continue
            if label in {"c++17", "c++"} and (chunk.language != "cpp" or not chunk.symbols):
                continue
            if label == "docker" and PurePosixPath(chunk.citation.path).name != "Dockerfile":
                continue
            actual = tuple(sorted(vocabulary & tokens(chunk.keywords)))
            if actual:
                matches.append(RequirementMatch(requirement, actual, score, chunk.citation))
                break
    return matches
