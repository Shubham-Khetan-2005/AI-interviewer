"""Extract project and requirement candidates from the supplied text files."""
from dataclasses import dataclass, field
from pathlib import Path
import re
from urllib.parse import urlsplit

from .contracts import Repo

DOCUMENT_BYTES = 1024 * 1024
URL = re.compile(r"https?://[^\s<>\])]+", re.IGNORECASE)
BULLET = re.compile(r"^(?:[-*+•]|\d+[.)])\s+")
PROJECT_HEADING = re.compile(r"^(?:(?:selected|personal|technical|academic)\s+)?projects?(?:\s+experience)?$", re.I)
OTHER_HEADINGS = {
    "education", "skills", "technical skills", "experience", "work experience",
    "activities", "achievements", "awards", "certifications", "interests", "contact",
    "publications", "summary", "volunteering", "references", "languages",
}


@dataclass
class ResumeProject:
    name: str
    claims: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    repo: str | None = None
    match_rule: str = "unmatched"


@dataclass(frozen=True)
class Requirement:
    id: str
    label: str
    quote: str
    priority: str


def read_text(path: str, limit: int = DOCUMENT_BYTES) -> str:
    with Path(path).open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Input document exceeds the preparation byte budget")
    return data.decode("utf-8-sig", errors="replace")


def canonical_url(url: str) -> tuple[str, str]:
    try:
        parsed = urlsplit(url.rstrip(".,;"))
        return (parsed.hostname or "", parsed.path.rstrip("/").removesuffix(".git"))
    except ValueError:
        return "", ""


def _name_key(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def extract_projects(text: str, repos: list[Repo]) -> list[ResumeProject]:
    projects = []
    current = None
    active = False
    claim_open = False
    after_blank = True
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            after_blank = True
            claim_open = False
            continue
        title = line.strip("#* ").rstrip(":")
        if PROJECT_HEADING.fullmatch(title):
            active = True
            current = None
            continue
        if title.casefold() in OTHER_HEADINGS or (active and re.match(r"^#{1,2}\s", line)):
            active = False
            current = None
            continue
        if not active:
            continue
        urls = URL.findall(line)
        if urls and (line.startswith(("http://", "https://", "[Git", "[Repo")) or
                     not after_blank and re.match(r"^(?:repo(?:sitory)?|source|github)\s*:", line, re.I)):
            if current is None:
                current = ResumeProject(canonical_url(urls[0])[1].split("/")[-1] or "Project")
                projects.append(current)
            current.urls.extend(urls)
        elif BULLET.match(line) and current is not None:
            current.claims.append(line)
            current.urls.extend(urls)
            claim_open = True
        elif current is not None and claim_open and raw[:1].isspace():
            current.claims[-1] += "\n" + raw
        else:
            name = URL.sub("", BULLET.sub("", title)).strip(" []()|")
            name = re.split(r"\s+(?:[-–—|]|\()\s*", name, maxsplit=1)[0].strip("* ")
            if name:
                current = ResumeProject(name, urls=urls)
                projects.append(current)
            claim_open = False
        after_blank = False

    # Recover projects explicitly linked to known repositories when a resume has no project heading.
    if not projects:
        links = {canonical_url(url) for url in URL.findall(text)}
        projects.extend(ResumeProject(repo.name, urls=[repo.url]) for repo in repos
                        if canonical_url(repo.url) in links)
    return projects


def match_projects(projects: list[ResumeProject], repos: list[Repo]):
    unused = {repo.name: repo for repo in repos}
    matchers = (
        ("exact_url", lambda project, repo: canonical_url(repo.url) != ("", "") and
         any(canonical_url(url) == canonical_url(repo.url) for url in project.urls)),
        ("exact_name", lambda project, repo: not project.urls and _name_key(project.name) == _name_key(repo.name)),
    )
    for rule, matches in matchers:
        candidates = [
            (project, [repo.name for repo in unused.values() if matches(project, repo)])
            for project in projects if project.repo is None
        ]
        proposals = [(project, names[0]) for project, names in candidates if len(names) == 1]
        for project, name in proposals:
            if sum(other_name == name for _, other_name in proposals) == 1:
                project.repo = name
                project.match_rule = rule
                unused.pop(name)
    return unused


def extract_requirements(text: str) -> list[Requirement]:
    rows = []
    active = False
    priority = "unspecified"
    for raw in text.splitlines():
        line = raw.strip()
        heading = line.strip("#* ").rstrip(":").casefold()
        if heading in {"requirements", "qualifications", "technical requirements", "what you bring", "technical skills"}:
            active = True
            continue
        if heading in {"must have", "must-have", "required", "required skills", "minimum qualifications"}:
            priority = "required"
            active = True
            continue
        if heading in {"nice to have", "nice-to-have", "preferred", "preferred qualifications", "good to have"}:
            priority = "preferred"
            active = True
            continue
        if line.startswith("#"):
            active = False
            priority = "unspecified"
        if active and BULLET.match(line):
            rows.append((line, priority))
        elif active and raw[:1].isspace() and line and rows:
            quote, previous_priority = rows[-1]
            rows[-1] = (quote + "\n" + raw, previous_priority)
    if not rows and len(text.splitlines()) <= 4:
        rows = [(line.strip(), "unspecified") for line in text.splitlines()
                if line.strip() and not line.startswith("#")]
    requirements = []
    for quote, priority in rows:
        body = BULLET.sub("", quote)
        label = body.split(":", 1)[0] if ":" in body else " ".join(body.split()[:12])
        label = " ".join(label.strip("* ").split())
        if label:
            requirements.append(Requirement(f"R{len(requirements) + 1}", label, quote, priority))
    return requirements
