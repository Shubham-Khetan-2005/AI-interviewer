"""Prepare an official brief and a reusable candidate-scoped evidence snapshot."""
from dataclasses import dataclass
from pathlib import PurePosixPath
import subprocess
from time import monotonic
from typing import Callable

from .assessment import RequirementMatch, check_claims, relevance
from .builds import BuildSummary, analyze_build
from .contracts import (
    Area, Brief, Code, CommitRef, Evidence, ProjectBrief, Statement, StartParams, TextRef, Topic,
)
from .inputs import Requirement, ResumeProject, extract_projects, extract_requirements, match_projects, read_text
from .repository import Repository, inspect_repository
from .retrieval import BM25, Retriever
from .syntax import CodeChunk, ParsedSource, SourceParser

QUESTION_BUDGET = 10
PREPARATION_SECONDS = 540


@dataclass
class PreparedRepository:
    repository: Repository
    parsed: list[ParsedSource]
    chunks: list[CodeChunk]
    build: BuildSummary | None
    matches: list[RequirementMatch]


@dataclass
class Preparation:
    params: StartParams
    brief: Brief
    requirements: list[Requirement]
    projects: list[ResumeProject]
    repositories: dict[str, PreparedRepository]
    evidence_by_id: dict[str, CodeChunk]
    index: Retriever
    unlisted_repositories: list[str]


def _code_anchor(chunks: list[CodeChunk]) -> CodeChunk | None:
    # Prefer a definition in implementation code. A filename alone provides weaker context.
    def priority(chunk):
        path = PurePosixPath(chunk.citation.path)
        return (
            "test" in path.name.casefold() or any(part in {"tests", "test"} for part in path.parts[:-1]),
            chunk.language == "manifest",
            not any(symbol.kind != "import" for symbol in chunk.symbols),
            path.stem.casefold() in {"main", "__main__", "__init__"},
            chunk.citation.path, chunk.citation.start_line,
        )

    return min(chunks, key=priority, default=None)


def _project_brief(project: ResumeProject, repo: PreparedRepository | None) -> ProjectBrief:
    citable = repo is not None and repo.repository.reference == "main"
    chunks = repo.chunks if citable else []
    build = repo.build if repo else None
    claims = check_claims(project.claims, chunks, build)
    statements = []
    overview = "No supplied repository could be matched with confidence."
    relevance_text = "No source evidence was found for the extracted requirements."
    if repo:
        overview = ("The matched snapshot has no parsed source available." if citable else
                    "Repository source lacks an official main-branch citation.")
        anchor = _code_anchor(chunks)
        if anchor:
            cited = anchor.citation
            definition = next((symbol for symbol in anchor.symbols
                               if symbol.kind != "import" and
                               cited.start_line <= symbol.start_line <= cited.end_line), None)
            overview = f"The snapshot contains implementation or setup in {cited.path}."
            if definition:
                overview = f"The {anchor.language} implementation includes {definition.name} in {cited.path}."
            statements.append(Statement(text=overview, evidence=[cited]))
        if citable and repo.repository.commits:
            commit = next((commit for commit in repo.repository.commits if commit.touches_source),
                          repo.repository.commits[0])
            parsed_paths = {chunk.citation.path for chunk in chunks}
            change = next((change for change in commit.changes if change.path in parsed_paths), None)
            text = f"Git records commit {commit.id[:10]} in the supplied history."
            if change:
                text = f"Commit {commit.id[:10]} changes {change.path} (+{change.added}/-{change.deleted})."
            statements.append(Statement(text=text, evidence=[CommitRef(repo=project.repo, commit=commit.id)]))
        if build:
            statements.extend(build.statements())
        if citable and repo.matches:
            labels = ", ".join(match.requirement.label for match in repo.matches)
            relevance_text = f"Code has signals related to {labels}."
            for match in repo.matches:
                statements.append(Statement(
                    text=f"Potential job-fit topic for {match.requirement.label}.",
                    evidence=[match.evidence, TextRef(type="job_description", quote=match.requirement.quote)],
                ))
    return ProjectBrief(name=project.name, repo=project.repo, overview=overview, relevance=relevance_text,
                        build_status=build.input.status if build else "unknown",
                        claims=claims, statements=statements)


def _rank(repo: PreparedRepository | None) -> tuple[int, int, int]:
    matches = repo.matches if repo else []
    return (-sum(match.requirement.priority == "required" for match in matches),
            -sum(match.requirement.priority == "unspecified" for match in matches),
            -sum(match.requirement.priority == "preferred" for match in matches))


def _plan(projects, repositories, requirements):
    if not projects:
        return []
    lead = projects[0]
    repo = repositories.get(lead.repo)
    anchor = _code_anchor(repo.chunks) if repo and repo.repository.reference == "main" else None
    code: list[Evidence] = [anchor.citation] if anchor else []
    ownership: list[Evidence] = list(code)
    if repo and repo.repository.reference == "main":
        commit = next((commit for commit in repo.repository.commits if commit.touches_source), None)
        if commit:
            ownership.append(CommitRef(repo=lead.repo, commit=commit.id))
    topics = [
        Topic(area="ownership", focus="Establish the candidate’s contribution and trace a concrete change.",
              project=lead.name, evidence=ownership),
        Topic(area="understanding", focus="Walk through a concrete input and the resulting behavior.",
              project=lead.name, evidence=code),
        Topic(area="design_reasoning", focus="Explain the trade-off in the implementation and how it handles a failure.",
              project=lead.name, evidence=code),
    ]
    ordered_requirements = sorted(requirements, key=lambda req: {"required": 0, "unspecified": 1, "preferred": 2}[req.priority])
    # Reserve early interleaved slots for secondary projects so they are not starved by job_fit/follow-ups.
    secondary_topics: list[Topic] = []
    for project in projects[1:]:
        secondary = repositories.get(project.repo)
        example = (_code_anchor(secondary.chunks)
                   if secondary and secondary.repository.reference == "main" else None)
        sec_code = [example.citation] if example else []
        secondary_topics.append(Topic(
            area="ownership", project=project.name,
            focus="Clarify responsibility for a specific part of this project.",
            evidence=sec_code,
        ))
        if len(projects) <= 3:
            secondary_topics.append(Topic(
                area="understanding", project=project.name,
                focus="Walk through the core implementation and data flow of this project.",
                evidence=sec_code,
            ))

    fit_slots = max(1, QUESTION_BUDGET - len(topics) - len(secondary_topics))
    fit_topics: list[Topic] = []
    for req in ordered_requirements[:fit_slots]:
        pair = next(((p, match) for p in projects if p.repo in repositories
                     and repositories[p.repo].repository.reference == "main"
                     for match in repositories[p.repo].matches if match.requirement == req), None)
        citations = [pair[1].evidence] if pair else code
        fit_topics.append(Topic(
            area="job_fit", focus=f"Connect the project implementation to {req.label}.",
            project=pair[0].name if pair else lead.name, requirement_ids=[req.id],
            evidence=[*citations, TextRef(type="job_description", quote=req.quote)],
        ))
    if not ordered_requirements:
        fit_topics.append(Topic(area="job_fit", focus="Ask which implementation choices transfer to the role.",
                                project=lead.name, evidence=code))

    # Interleave: 1st secondary project after first 2 job_fit slots, then alternate remaining.
    if fit_topics:
        topics.extend(fit_topics[:2])
    if secondary_topics:
        topics.append(secondary_topics[0])
    for ft in fit_topics[2:]:
        topics.append(ft)
    for st in secondary_topics[1:]:
        if len(topics) >= QUESTION_BUDGET:
            break
        topics.append(st)
    return topics[:QUESTION_BUDGET]


class PreparationEngine:
    def __init__(self, *, allow_python_fallback: bool = False,
                 index_factory: Callable[[list[CodeChunk]], Retriever] = BM25):
        self.parser = SourceParser(allow_python_fallback=allow_python_fallback)
        self.index_factory = index_factory

    def prepare(self, params: StartParams) -> Preparation:
        deadline = monotonic() + PREPARATION_SECONDS
        resume = read_text(params.resume.text_path)
        requirements = extract_requirements(read_text(params.job_description.path))
        projects = extract_projects(resume, params.repos)
        unlisted = match_projects(projects, params.repos)
        builds = {build.repo: analyze_build(build) for build in params.build_results}
        repositories = {}
        for spec in sorted(params.repos, key=lambda repository: repository.name):
            repo = inspect_repository(spec, deadline)
            parsed = []
            for source in repo.sources:
                if monotonic() >= deadline:
                    repo.warnings.append("Syntax scan reached the preparation time budget.")
                    break
                try:
                    parsed.append(self.parser.parse(spec.name, source))
                except (OSError, ValueError, RuntimeError, LookupError, subprocess.SubprocessError):
                    parsed.append(ParsedSource(source, "failed", True, [], []))
            if any(item.parser == "unavailable" for item in parsed):
                repo.warnings.append("Tree-sitter is unavailable for some files in this development run.")
            if any(item.malformed for item in parsed):
                repo.warnings.append("Some source files contain syntax errors.")
            chunks = [chunk for item in parsed for chunk in item.chunks]
            repositories[spec.name] = PreparedRepository(repo, parsed, chunks, builds.get(spec.name), [])
        all_chunks = [chunk for repo in repositories.values() for chunk in repo.chunks]
        index = self.index_factory(all_chunks)
        for name, repo in repositories.items():
            repo.matches = relevance(requirements, name, index)
        ranked = sorted(projects, key=lambda project: _rank(repositories.get(project.repo)))
        used = set()
        for project in ranked:
            base = project.name
            suffix = 2
            while project.name in used:
                project.name = f"{base} ({suffix})"
                suffix += 1
            used.add(project.name)
        briefs = [_project_brief(project, repositories.get(project.repo)) for project in ranked]
        summary = (
            f"Matched {sum(project.repo is not None for project in ranked)} of {len(ranked)} resume projects "
            "to supplied repositories. Project order follows the job requirements with source evidence."
        )
        brief = Brief(summary=summary, projects=briefs, plan=_plan(ranked, repositories, requirements))
        return Preparation(params, brief, requirements, ranked, repositories,
                           {chunk.id: chunk for chunk in all_chunks}, index, sorted(unlisted))
