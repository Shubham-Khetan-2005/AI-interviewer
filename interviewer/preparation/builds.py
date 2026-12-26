"""Summarize the organizer's supplied artifacts without executing commands."""
from dataclasses import dataclass
import re

from .contracts import Build, BuildRef, Statement
from .inputs import read_text

DIAGNOSTIC = re.compile(
    r"\b(?:error|exception|traceback|failed|failure|cannot find|undefined reference|"
    r"segmentation fault|sanitizer|assertion)\b|\b\w+(?:Error|Exception):", re.IGNORECASE,
)


@dataclass(frozen=True)
class Diagnostic:
    source: str
    line: int
    quote: str


@dataclass
class BuildSummary:
    input: Build
    log: str
    run_output: str
    diagnostics: list[Diagnostic]
    warnings: list[str]

    def statements(self) -> list[Statement]:
        result = [Statement(
            text=f"The supplied build exit code was {self.input.build_exit_code}.",
            evidence=[BuildRef(repo=self.input.repo)],
        )]
        if self.input.run_exit_code is not None:
            result.append(Statement(
                text=f"The supplied run exit code was {self.input.run_exit_code}.",
                evidence=[BuildRef(repo=self.input.repo)],
            ))
        if self.diagnostics:
            diagnostic = self.diagnostics[0]
            result.append(Statement(
                text=f"The supplied {diagnostic.source} contains a diagnostic line.",
                evidence=[BuildRef(repo=self.input.repo, quote=diagnostic.quote)],
            ))
        return result


def analyze_build(build: Build) -> BuildSummary:
    result = BuildSummary(build, "", "", [], [])
    for artifact, path in (("log", build.build_log_path), ("run_output", build.run_output_path)):
        if path is None:
            continue
        try:
            text = read_text(path)
        except (OSError, ValueError):
            result.warnings.append(f"Supplied {artifact} could not be read within the byte budget.")
            continue
        setattr(result, artifact, text)
        if not text.strip():
            result.warnings.append(f"Supplied {artifact} is empty.")
        for number, line in enumerate(text.splitlines(), 1):
            if len(line.strip()) <= 350 and DIAGNOSTIC.search(line):
                result.diagnostics.append(Diagnostic(artifact, number, line.strip()))
                if sum(item.source == artifact for item in result.diagnostics) == 3:
                    break
    if (build.build_exit_code == 0) != (build.status == "success"):
        result.warnings.append("Supplied build status and exit code disagree.")
    return result
