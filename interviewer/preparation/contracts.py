"""The Phase 1 adapter uses the starter kit's start and brief contract."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(pattern=r"\S")]
Area = Literal["ownership", "understanding", "design_reasoning", "job_fit"]
Mode = Literal["copilot", "ai_only"]


class Input(BaseModel):
    model_config = ConfigDict(strict=True)


class Resume(Input):
    pdf_path: Text
    text_path: Text


class Repo(Input):
    name: Text
    url: Text
    path: Text


class JobDescription(Input):
    path: Text


class Build(Input):
    repo: Text
    status: Literal["success", "failure"]
    environment: Text
    build_command: Text
    build_exit_code: int
    build_log_path: Text
    run_command: Text | None
    run_exit_code: int | None
    run_output_path: Text | None


class StartParams(Input):
    resume: Resume
    repos: list[Repo]
    job_description: JobDescription
    build_results: list[Build]
    mode: Mode


class Code(BaseModel):
    type: Literal["code"] = "code"
    repo: str
    path: str
    start_line: int
    end_line: int


class CommitRef(BaseModel):
    type: Literal["commit"] = "commit"
    repo: str
    commit: str


class BuildRef(BaseModel):
    type: Literal["build"] = "build"
    repo: str
    quote: str | None = None


class TextRef(BaseModel):
    type: Literal["resume", "job_description"]
    quote: str


Evidence = Annotated[Code | CommitRef | BuildRef | TextRef, Field(discriminator="type")]


class ClaimCheck(BaseModel):
    claim: str
    status: Literal["verified", "contradicted", "unverifiable"] = "unverifiable"
    evidence: list[Evidence]
    reason: str


class Statement(BaseModel):
    text: str
    evidence: list[Evidence] = Field(min_length=1)


class ProjectBrief(BaseModel):
    name: str
    repo: str | None
    overview: str
    relevance: str
    build_status: Literal["success", "failure", "unknown"]
    claims: list[ClaimCheck]
    statements: list[Statement]


class Topic(BaseModel):
    area: Area
    focus: str
    project: str | None = None
    requirement_ids: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class Brief(BaseModel):
    summary: str
    projects: list[ProjectBrief]
    plan: list[Topic] = Field(max_length=10)

    def harness_dict(self) -> dict:
        payload = self.model_dump(mode="json", exclude_none=True)
        for project, rendered in zip(self.projects, payload["projects"], strict=True):
            rendered["repo"] = project.repo
        return payload
