"""Contracts and pluggable interfaces for the Phase 2 interview engine."""
from dataclasses import dataclass, field
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field

from ..preparation.contracts import Area, BuildRef, Code, CommitRef, Evidence, Mode, TextRef
from ..preparation.syntax import CodeChunk

Verdict = Literal["Author", "Not Author", "Inconclusive"]


class AnswerRef(BaseModel):
    type: Literal["answer"] = "answer"
    turn: int
    quote: str


InterviewEvidence = Annotated[Code | CommitRef | BuildRef | TextRef | AnswerRef, Field(discriminator="type")]


class Suggestion(BaseModel):
    question: str | None
    reason: str
    area: Area | None = None
    project: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)

    def harness_dict(self) -> dict:
        payload = self.model_dump(mode="json", exclude_none=True)
        payload["question"] = self.question
        return payload


class Feedback(BaseModel):
    assessment: str
    follow_up: str | None = None
    evidence: list[InterviewEvidence] = Field(default_factory=list)

    def harness_dict(self) -> dict:
        payload = self.model_dump(mode="json", exclude_none=True)
        payload["follow_up"] = self.follow_up
        return payload


class NoteItem(BaseModel):
    text: str
    evidence: list[InterviewEvidence] = Field(default_factory=list)


class Notes(BaseModel):
    verified: list[NoteItem] = Field(default_factory=list)
    contradicted: list[NoteItem] = Field(default_factory=list)
    unclear: list[NoteItem] = Field(default_factory=list)

    def harness_dict(self) -> dict:
        return self.model_dump(mode="json", exclude_none=True)


class ProjectVerdict(BaseModel):
    name: str
    repo: str | None
    verdict: Verdict = "Inconclusive"
    evidence: list[InterviewEvidence] = Field(default_factory=list)


class SkillScore(BaseModel):
    level: int | None = None
    evidence: list[InterviewEvidence] = Field(default_factory=list)


class JobFitScore(BaseModel):
    requirement: str
    level: int | None = None
    evidence: list[InterviewEvidence] = Field(default_factory=list)


class Report(BaseModel):
    verdict: Verdict = "Inconclusive"
    evidence: list[InterviewEvidence] = Field(default_factory=list)
    summary: str
    projects: list[ProjectVerdict] = Field(default_factory=list)
    skills: dict[Literal["ownership", "understanding", "design_reasoning"], SkillScore]
    job_fit: list[JobFitScore] = Field(default_factory=list)
    heuristics: list[dict] = Field(default_factory=list)

    def harness_dict(self) -> dict:
        payload = self.model_dump(mode="json")
        return payload


@dataclass(frozen=True)
class QuestionContext:
    turn_number: int
    remaining_budget: int
    mode: Mode
    area: Area
    project: str | None
    repo: str | None
    focus: str
    requirement_ids: list[str]
    code_chunks: list[CodeChunk]
    evidence: list[Evidence]
    asked_questions: tuple[str, ...]
    last_question: str | None = None
    last_answer: str | None = None
    last_follow_up_hint: str | None = None
    is_follow_up: bool = False
    project_overview: str | None = None
    project_build_status: str | None = None
    open_claims: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    previous_turns: tuple[dict, ...] = ()
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class GeneratedQuestion:
    question: str
    reason: str
    area: Area
    project: str | None = None
    evidence: list[Evidence] = field(default_factory=list)
    expected_points: tuple[str, ...] = ()
    used_fallback: bool = False
    fallback_reason: str | None = None


@dataclass(frozen=True)
class EvaluationContext:
    turn: int
    question: str
    answer: str
    area: Area
    project: str | None
    repo: str | None
    requirement_ids: list[str]
    code_chunks: list[CodeChunk]
    expected_points: tuple[str, ...] = ()
    previous_turns: tuple[dict, ...] = ()
    commit_context: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerEvaluation:
    assessment: str
    follow_up: str | None = None
    needs_follow_up: bool = False
    evidence_sufficient: bool = True
    evidence: list[Evidence] = field(default_factory=list)
    verified_notes: list[NoteItem] = field(default_factory=list)
    contradicted_notes: list[NoteItem] = field(default_factory=list)
    unclear_notes: list[NoteItem] = field(default_factory=list)
    claims: tuple[dict, ...] = ()
    used_fallback: bool = False
    fallback_reason: str | None = None
    raw_model_output: str | None = None
    retrieved_snippets: dict[str, dict] = field(default_factory=dict)


class QuestionGenerator(Protocol):
    def generate(self, context: QuestionContext) -> GeneratedQuestion: ...


class AnswerEvaluator(Protocol):
    def evaluate(self, context: EvaluationContext) -> AnswerEvaluation: ...
