"""Read committed blobs and summarize diffs without invoking candidate code."""
from dataclasses import dataclass, field
import os
from pathlib import Path, PurePosixPath
import subprocess
from time import monotonic

from .contracts import Repo

IGNORED_DIRS = {
    "node_modules", "vendor", "vendors", "third_party", "third-party", "dist",
    "build", "out", "target", "coverage", "__pycache__", "venv", "generated",
    "bower_components", "site-packages", "bin", "obj",
}
LANGUAGES = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx", ".go": "go",
    ".rs": "rust", ".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp",
    ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".html": "html",
    ".css": "css", ".sql": "sql", ".sh": "bash",
}
MANIFESTS = {
    "pyproject.toml", "requirements.txt", "package.json", "go.mod", "Cargo.toml",
    "pom.xml", "build.gradle", "Dockerfile", "Makefile", "CMakeLists.txt",
}
MAX_FILE_BYTES = 256 * 1024
MAX_REPO_BYTES = 12 * 1024 * 1024
MAX_FILES = 1500
MAX_COMMITS = 100


def clean(path: str) -> bool:
    parts = path.split("/")
    return (
        not any(part.startswith(".") or part.casefold() in IGNORED_DIRS for part in parts)
        and all(part.isprintable() and "\\" not in part for part in parts)
        and not parts[-1].endswith((".min.js", ".min.css", ".generated.py", ".generated.ts"))
    )


@dataclass(frozen=True)
class Source:
    path: str
    language: str
    data: bytes
    committed: bool


@dataclass(frozen=True)
class Change:
    path: str
    added: int
    deleted: int


@dataclass
class Commit:
    id: str
    contributor: str
    changes: list[Change] = field(default_factory=list)

    @property
    def touches_source(self) -> bool:
        return any(PurePosixPath(change.path).suffix.lower() in LANGUAGES for change in self.changes)


@dataclass
class Repository:
    spec: Repo
    sources: list[Source] = field(default_factory=list)
    commits: list[Commit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contributors: dict[str, int] = field(default_factory=dict)
    reference: str | None = None
    skipped: dict[str, int] = field(default_factory=dict)


class Git:
    def __init__(self, root: Path, deadline: float):
        self.root = root
        self.deadline = deadline
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1",
                        GIT_TERMINAL_PROMPT="0", LC_ALL="C")

    def read(self, *args: str) -> bytes:
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Preparation repository budget reached")
        return subprocess.check_output(
            ["git", "--no-pager", f"--git-dir={self.root / '.git'}", "-c",
             f"safe.directory={self.root}", "-c", "protocol.allow=never",
             "-c", "core.hooksPath=/dev/null", *args],
            env=self.env, cwd=self.root, stderr=subprocess.DEVNULL, timeout=min(15, remaining),
        )


def history(git: Git, result: Repository, revision: str, non_regular_paths: set[str]):
    data = git.read("log", "--format=%x00commit:%H%x00%ae", "--no-show-signature",
                    "--no-ext-diff", "--no-textconv", "--no-renames", "--numstat", "-z",
                    f"--max-count={MAX_COMMITS + 1}", revision, "--")
    authors = {}
    for record in data.split(b"\0commit:")[1:]:
        fields = record.split(b"\0")
        if len(fields) < 2:
            continue
        if len(result.commits) == MAX_COMMITS:
            result.warnings.append("Git history was sampled.")
            break
        identifier = authors.setdefault(fields[1].strip().lower(), f"contributor-{len(authors) + 1}")
        commit = Commit(fields[0].decode("ascii"), identifier)
        for field in fields[2:]:
            parts = field.lstrip(b"\n").split(b"\t", 2)
            if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            path = parts[2].decode("utf-8", "replace")
            if (path not in non_regular_paths and clean(path)
                    and (PurePosixPath(path).suffix.lower() in LANGUAGES or PurePosixPath(path).name in MANIFESTS)):
                commit.changes.append(Change(path, int(parts[0]), int(parts[1])))
        result.commits.append(commit)
        result.contributors[identifier] = result.contributors.get(identifier, 0) + 1


def _skip(result: Repository, reason: str):
    result.skipped[reason] = result.skipped.get(reason, 0) + 1


def _source_language(result: Repository, path: str) -> str | None:
    if not clean(path):
        _skip(result, "excluded")
        return None
    file_path = PurePosixPath(path)
    language = LANGUAGES.get(file_path.suffix.lower())
    if language is None and file_path.name in MANIFESTS:
        language = "manifest"
    if language is None:
        _skip(result, "unsupported")
    return language


def _source(result: Repository, path: str, language: str, data: bytes, committed: bool):
    if len(data) > MAX_FILE_BYTES:
        _skip(result, "oversized")
        return
    if b"\x00" in data:
        _skip(result, "binary")
        return
    if b"@generated" in data[:1024].lower() or b"do not edit" in data[:256].lower():
        _skip(result, "generated")
        return
    try:
        data.decode("utf-8")
    except UnicodeError:
        _skip(result, "invalid_utf8")
        return
    result.sources.append(Source(path, language, data, committed))


def _working_tree(root: Path, result: Repository, deadline: float):
    total = 0
    for folder, directories, files in os.walk(root, followlinks=False):
        base = Path(folder)
        directories[:] = sorted(name for name in directories if
                                 clean((base / name).relative_to(root).as_posix())
                                 and not (base / name).is_symlink())
        for name in sorted(files):
            path = base / name
            relative = path.relative_to(root).as_posix()
            if len(result.sources) >= MAX_FILES or total >= MAX_REPO_BYTES or monotonic() >= deadline:
                result.warnings.append("Working-tree scan reached its file, byte or time budget.")
                return
            language = _source_language(result, relative)
            if language is None or path.is_symlink() or not path.is_file():
                continue
            try:
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(descriptor, "rb") as stream:
                    data = stream.read(min(MAX_FILE_BYTES, MAX_REPO_BYTES - total) + 1)
            except OSError:
                _skip(result, "unreadable")
                continue
            if len(data) > MAX_REPO_BYTES - total:
                result.warnings.append("Working-tree scan reached its byte budget.")
                return
            _source(result, relative, language, data, committed=False)
            total += len(data)


def inspect_repository(spec: Repo, deadline: float) -> Repository:
    root = Path(spec.path).resolve()
    result = Repository(spec)
    git = Git(root, deadline)
    try:
        if (root / ".git").is_symlink() or not (root / ".git").is_dir():
            raise OSError("Normal Git metadata directory unavailable")
        try:
            revision = git.read("rev-parse", "--verify", "refs/heads/main^{commit}").decode().strip()
            result.reference = "main"
        except subprocess.CalledProcessError:
            revision = git.read("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
            result.reference = "HEAD"
        entries = git.read("ls-tree", "-r", "-z", "-l", revision).split(b"\0")
    except (OSError, subprocess.SubprocessError):
        result.reference = None
        result.warnings.append("Committed source and Git history are unavailable. Scanning the working tree for internal use.")
        _working_tree(root, result, deadline)
        return result
    if result.reference != "main":
        result.warnings.append("The checked-out commit is indexed for internal use. Official citations require main.")
    total = 0
    non_regular_paths = set()
    for entry in entries:
        if not entry:
            continue
        info, raw_path = entry.split(b"\t", 1)
        mode, kind, oid, size = info.split()
        try:
            path = raw_path.decode("utf-8")
        except UnicodeError:
            _skip(result, "invalid_path")
            continue
        if kind != b"blob" or mode not in {b"100644", b"100755"}:
            non_regular_paths.add(path)
            _skip(result, "non_regular")
            continue
        language = _source_language(result, path)
        if language is None:
            continue
        if int(size) > MAX_FILE_BYTES:
            _skip(result, "oversized")
            continue
        if len(result.sources) >= MAX_FILES or total + int(size) > MAX_REPO_BYTES or monotonic() >= deadline:
            result.warnings.append("Source scan reached its file, byte or time budget.")
            break
        try:
            data = git.read("cat-file", "blob", oid.decode("ascii"))
        except (OSError, subprocess.SubprocessError):
            _skip(result, "unreadable")
            continue
        _source(result, path, language, data, committed=True)
        total += len(data)
    try:
        history(git, result, revision, non_regular_paths)
    except (OSError, subprocess.SubprocessError):
        result.warnings.append("Git history could not be summarized.")
    return result
