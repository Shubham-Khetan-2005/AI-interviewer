"""Deterministic Phase 2 interview state machine and orchestration."""
from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re
from time import monotonic

from ..preparation.contracts import Area, Evidence, Mode, TextRef, Topic
from ..preparation.engine import Preparation, QUESTION_BUDGET
from ..preparation.retrieval import tokens
from ..preparation.syntax import CodeChunk
from .contracts import (
    AnswerEvaluation, AnswerEvaluator, EvaluationContext, Feedback, GeneratedQuestion,
    JobFitScore, NoteItem, Notes, ProjectVerdict, QuestionContext, QuestionGenerator,
    Report, SkillScore, Suggestion,
)

ALL_AREAS: tuple[Area, ...] = ("ownership", "understanding", "design_reasoning", "job_fit")
MIN_AI_ONLY_TURNS = 5

_AREA_KEYWORDS: dict[Area, set[str]] = {
    "ownership": {"wrote", "author", "commit", "built", "implemented", "personally", "debugged", "refactor", "own"},
    "understanding": {"work", "works", "flow", "explain", "trace", "happen", "happens", "does", "step", "walk"},
    "design_reasoning": {"why", "trade", "tradeoff", "instead", "alternative", "chose", "choose", "constraint", "scale", "extend", "adapt"},
    "job_fit": {"requirement", "sql", "rest", "api", "docker", "redis", "postgres", "test", "testing", "linux", "java", "python", "javascript", "c++"},
}


def _one_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def _normalize_question(text: str) -> str:
    return _one_line(text).casefold()


def _answer_quote(answer: str, max_chars: int = 160) -> str | None:
    cleaned = _one_line(answer)
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] or cleaned[:max_chars]


def _is_test_path(path: str) -> bool:
    posix = PurePosixPath(path)
    return "test" in posix.name.casefold() or any(part in {"tests", "test"} for part in posix.parts[:-1])


class DeterministicQuestionGenerator:
    """Model-independent question generator grounded in Preparation artifacts."""

    def generate(self, context: QuestionContext) -> GeneratedQuestion:
        project_label = context.project or "the project"
        anchor = context.code_chunks[0] if context.code_chunks else None
        location = f"{anchor.citation.path}:{anchor.citation.start_line}-{anchor.citation.end_line}" if anchor else None
        if context.is_follow_up:
            if location:
                question = _one_line(
                    f"In {project_label}, looking specifically at {location}, what concrete edge case or constraint did you handle there?"
                )
            else:
                question = _one_line(
                    f"Can you walk through one concrete technical detail or edge case in {project_label} for {context.focus}?"
                )
            reason = _one_line(f"Follow-up on {context.area} for {project_label} to gather concrete code-grounded detail.")
        elif context.area == "ownership":
            if location:
                question = _one_line(
                    f"In {project_label} ({location}), what part of that implementation did you write yourself and what broke first while building it?"
                )
            else:
                question = _one_line(
                    f"For {project_label}, which components did you implement yourself and how did you verify them?"
                )
            reason = _one_line(f"Probe {context.area} on {project_label} using code-grounded context.")
        elif context.area == "understanding":
            if location:
                question = _one_line(
                    f"Walk me through how {project_label} executes the logic in {location} from input to output."
                )
            else:
                question = _one_line(f"In a few sentences, how does {project_label} work end to end?")
            reason = _one_line(f"Assess {context.area} of {project_label} against its source implementation.")
        elif context.area == "design_reasoning":
            if location:
                question = _one_line(
                    f"Why did you structure {location} in {project_label} this way instead of an alternative approach?"
                )
            else:
                question = _one_line(
                    f"What key design trade-offs did you make in {project_label}, and what would break under 10x load?"
                )
            reason = _one_line(f"Evaluate {context.area} and trade-off awareness in {project_label}.")
        else:
            req_text = ", ".join(context.requirement_ids) if context.requirement_ids else "the job requirements"
            if location:
                question = _one_line(
                    f"How does {location} in {project_label} satisfy {req_text}, and how would you adapt it for production?"
                )
            else:
                question = _one_line(
                    f"How does your work in {project_label} demonstrate readiness for {req_text}?"
                )
            reason = _one_line(f"Check job_fit ({req_text}) grounded in {project_label}.")
        return GeneratedQuestion(
            question=question,
            reason=reason,
            area=context.area,
            project=context.project,
            evidence=list(context.evidence),
        )


class DeterministicAnswerEvaluator:
    """Model-independent answer recorder and evidence linker (no authorship verdict)."""

    def evaluate(self, context: EvaluationContext) -> AnswerEvaluation:
        code_evidence: list[Evidence] = [chunk.citation for chunk in context.code_chunks[:2]]
        word_count = len(context.answer.split())
        if word_count == 0:
            assessment = (
                f"Turn {context.turn} recorded an empty answer for {context.area}; "
                "no technical claims were provided to evaluate."
            )
            unclear = [NoteItem(
                text=f"Turn {context.turn} ({context.area} claim): candidate provided an empty answer.",
                evidence=[],
            )]
            return AnswerEvaluation(
                assessment=assessment,
                follow_up=None,
                needs_follow_up=True,
                evidence_sufficient=False,
                evidence=[],
                unclear_notes=unclear,
            )
        answer_tokens = tokens(context.answer)
        code_tokens = set().union(*(tokens(c.keywords) | tokens(c.text) for c in context.code_chunks)) if context.code_chunks else set()
        technical_overlap = len(answer_tokens & code_tokens)
        concise_technical = technical_overlap >= 2 or word_count >= 8
        relevant_evidence = code_evidence if technical_overlap > 0 else []
        assessment = (
            f"Turn {context.turn} recorded ({word_count} word(s), {technical_overlap} code-token match(es)) for {context.area}"
            + (f" on {context.project}." if context.project else ".")
            + " Model-based claim verification is pending."
        )
        needs_follow_up = not concise_technical
        follow_up = (
            f"Ask for a concrete file, function, or trade-off in {context.project or 'the project'}."
            if needs_follow_up else None
        )
        unclear = [NoteItem(
            text=f"Turn {context.turn} ({context.area} claim): answer recorded; awaiting model-grounded claim verification.",
            evidence=relevant_evidence,
        )]
        return AnswerEvaluation(
            assessment=assessment,
            follow_up=follow_up,
            needs_follow_up=needs_follow_up,
            evidence_sufficient=concise_technical,
            evidence=relevant_evidence,
            unclear_notes=unclear,
        )


@dataclass
class TurnRecord:
    turn: int
    question: str
    was_suggested: bool
    suggested_question: str | None
    area: Area
    project: str | None
    requirement_ids: list[str]
    evidence: list[Evidence]
    answer: str | None = None
    feedback: Feedback | None = None
    claims: tuple[dict, ...] = ()
    used_fallback: bool = False
    raw_model_output: str | None = None
    answer_quote: str | None = None


@dataclass
class PlanSlot:
    area: Area
    focus: str
    project: str | None = None
    requirement_ids: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    asked_count: int = 0
    evidence_sufficient: bool = False
    needs_follow_up: bool = False
    follow_ups: int = 0


class InterviewSession:
    """Candidate-scoped deterministic state machine for Phase 2."""

    def __init__(
        self,
        preparation: Preparation,
        mode: Mode,
        *,
        question_generator: QuestionGenerator | None = None,
        answer_evaluator: AnswerEvaluator | None = None,
        budget: int = QUESTION_BUDGET,
    ):
        self.preparation = preparation
        self.mode: Mode = mode
        self.budget = budget
        self.question_generator = question_generator or DeterministicQuestionGenerator()
        self.answer_evaluator = answer_evaluator or DeterministicAnswerEvaluator()

        self.turns: list[TurnRecord] = []
        self.awaiting_record: bool = False
        self.completed: bool = False
        self.pending_suggestion: Suggestion | None = None
        self.pending_slot_index: int | None = None
        self.pending_chunks: list[CodeChunk] = []

        self.asked_normalized: set[str] = set()
        self.used_chunk_ids: set[str] = set()
        self.covered_areas: set[Area] = set()
        self.sufficient_areas: set[Area] = set()
        self.covered_projects: set[str] = set()
        self.covered_requirements: set[str] = set()
        self.fallback_count: int = 0

        self.verified_notes: list[NoteItem] = []
        self.contradicted_notes: list[NoteItem] = []
        self.unclear_notes: list[NoteItem] = self._initial_unclear_notes()

        self.slots: list[PlanSlot] = self._build_slots()

    def _initial_unclear_notes(self) -> list[NoteItem]:
        notes: list[NoteItem] = []
        for project in self.preparation.brief.projects:
            for claim in project.claims:
                if claim.status == "unverifiable":
                    notes.append(NoteItem(
                        text=f"[{project.name}] Unverified resume claim: {claim.claim}",
                        evidence=list(claim.evidence),
                    ))
        return notes

    def _build_slots(self) -> list[PlanSlot]:
        slots = [
            PlanSlot(
                area=topic.area,
                focus=topic.focus,
                project=topic.project,
                requirement_ids=list(topic.requirement_ids),
                evidence=list(topic.evidence),
            )
            for topic in self.preparation.brief.plan
        ]
        if not slots:
            primary_project = self.preparation.brief.projects[0].name if self.preparation.brief.projects else None
            for area in ALL_AREAS:
                slots.append(PlanSlot(area=area, focus=f"Assess {area}", project=primary_project))
        return slots

    @property
    def questions_asked(self) -> int:
        return len(self.turns)

    @property
    def remaining_budget(self) -> int:
        return max(0, self.budget - self.questions_asked)

    def _repo_for_project(self, project_name: str | None) -> str | None:
        if project_name is None:
            return None
        for project in self.preparation.brief.projects:
            if project.name == project_name:
                return project.repo
        return None

    def _citable_chunks(self, repo: str | None, query: str, limit: int = 3) -> list[CodeChunk]:
        hits = self.preparation.index.search(query, repo=repo, limit=max(limit * 4, 12))
        citable: list[tuple[CodeChunk, float]] = []
        for chunk, score in hits:
            prepared_repo = self.preparation.repositories.get(chunk.citation.repo)
            if prepared_repo is None or prepared_repo.repository.reference != "main":
                continue
            citable.append((chunk, score))
        # Preserve BM25 relevance (-score) within unused and non-test priority tiers.
        citable.sort(key=lambda item: (
            item[0].id in self.used_chunk_ids,
            _is_test_path(item[0].citation.path),
            -item[1],
            item[0].id,
        ))
        return [chunk for chunk, _score in citable[:limit]]

    def _should_stop_ai_only(self) -> bool:
        if self.mode != "ai_only":
            return False
        if self.questions_asked < MIN_AI_ONLY_TURNS:
            return False
        all_areas_sufficient = all(area in self.sufficient_areas for area in ALL_AREAS)
        all_slots_resolved = all(
            slot.evidence_sufficient or (slot.asked_count > 0 and slot.follow_ups >= 2)
            for slot in self.slots
        )
        return all_areas_sufficient and all_slots_resolved

    def _next_slot_index(self) -> int | None:
        # First prefer follow-up on the most recent turn if evaluation requested one and cap < 2.
        if self.turns and self.pending_slot_index is not None:
            last_turn = self.turns[-1]
            slot = self.slots[self.pending_slot_index] if 0 <= self.pending_slot_index < len(self.slots) else None
            if (
                slot is not None
                and slot.needs_follow_up
                and (last_turn.feedback is not None and last_turn.feedback.follow_up is not None)
                and slot.follow_ups < 2
            ):
                return self.pending_slot_index
        # Next pick unasked slots in areas without sufficient evidence yet.
        for idx, slot in enumerate(self.slots):
            if slot.asked_count == 0 and slot.area not in self.sufficient_areas:
                return idx
        # Next pick any remaining unasked slot.
        for idx, slot in enumerate(self.slots):
            if slot.asked_count == 0:
                return idx
        # Finally revisit slots that were asked but lack sufficient evidence (within follow-up cap).
        for idx, slot in enumerate(self.slots):
            if not slot.evidence_sufficient and slot.follow_ups < 2:
                return idx
        return None

    def suggest(self) -> Suggestion:
        if self.awaiting_record:
            raise RuntimeError("Cannot call suggest() after asked() before record().")
        if self.completed:
            raise RuntimeError("Cannot call suggest() after report().")
        if self.pending_suggestion is not None:
            return self.pending_suggestion

        if self.remaining_budget <= 0:
            suggestion = Suggestion(
                question=None,
                reason=f"The {self.budget}-question interview budget has been reached.",
            )
            self.pending_suggestion = suggestion
            return suggestion

        if self._should_stop_ai_only():
            suggestion = Suggestion(
                question=None,
                reason="AI-only stopping criteria met across all four skill areas.",
            )
            self.pending_suggestion = suggestion
            return suggestion

        slot_idx = self._next_slot_index()
        if slot_idx is None:
            if self.mode == "ai_only":
                suggestion = Suggestion(
                    question=None,
                    reason="All planned interview topics have been covered.",
                )
                self.pending_suggestion = suggestion
                return suggestion
            # In copilot mode, synthesize a targeted follow-up if budget remains and areas/projects remain.
            uncovered_area = next((a for a in ALL_AREAS if a not in self.covered_areas), "design_reasoning")
            project_name = self.preparation.brief.projects[0].name if self.preparation.brief.projects else None
            slot = PlanSlot(area=uncovered_area, focus=f"Deepen {uncovered_area}", project=project_name)
            self.slots.append(slot)
            slot_idx = len(self.slots) - 1

        slot = self.slots[slot_idx]
        repo = self._repo_for_project(slot.project)
        query = " ".join(part for part in [slot.focus, slot.project or "", *slot.requirement_ids] if part)
        chunks = self._citable_chunks(repo, query, limit=3)
        evidence: list[Evidence] = [c.citation for c in chunks[:2]] or list(slot.evidence[:2])
        is_follow_up = slot.asked_count > 0 and slot.follow_ups < 2
        last_turn = self.turns[-1] if self.turns else None
        last_answer = last_turn.answer if last_turn else None
        last_question = last_turn.question if last_turn else None
        last_follow_up_hint = last_turn.feedback.follow_up if (last_turn and last_turn.feedback) else None
        project_brief = next((p for p in self.preparation.brief.projects if p.name == slot.project), None)
        open_claims = tuple(c.claim for c in project_brief.claims if c.status == "unverifiable") if project_brief else ()
        req_labels = tuple(
            r.label for r in self.preparation.requirements
            if not slot.requirement_ids or r.id in slot.requirement_ids
        )
        prev_turns = tuple(
            {"turn": t.turn, "area": t.area, "question": t.question, "answer": t.answer}
            for t in self.turns[-3:]
        )

        suggest_deadline = monotonic() + 15.0
        fallback_gen = DeterministicQuestionGenerator()

        for attempt in range(3):
            remaining_seconds = suggest_deadline - monotonic()
            ctx = QuestionContext(
                turn_number=self.questions_asked + 1,
                remaining_budget=self.remaining_budget,
                mode=self.mode,
                area=slot.area,
                project=slot.project,
                repo=repo,
                focus=slot.focus if attempt == 0 else f"{slot.focus} (angle {attempt + 1})",
                requirement_ids=list(slot.requirement_ids),
                code_chunks=chunks,
                evidence=evidence,
                asked_questions=tuple(t.question for t in self.turns),
                last_question=last_question,
                last_answer=last_answer,
                last_follow_up_hint=last_follow_up_hint,
                is_follow_up=is_follow_up,
                project_overview=project_brief.overview if project_brief else None,
                project_build_status=project_brief.build_status if project_brief else None,
                open_claims=open_claims,
                requirements=req_labels,
                previous_turns=prev_turns,
                timeout_seconds=max(0.0, remaining_seconds),
            )
            if remaining_seconds <= 1.0 or (attempt > 0 and self.fallback_count > 0):
                generated = fallback_gen.generate(ctx)
            else:
                generated = self.question_generator.generate(ctx)
                if generated.used_fallback:
                    self.fallback_count += 1
            q_text = _one_line(generated.question)
            if _normalize_question(q_text) not in self.asked_normalized:
                suggestion = Suggestion(
                    question=q_text,
                    reason=_one_line(generated.reason),
                    area=generated.area,
                    project=generated.project,
                    evidence=list(generated.evidence),
                )
                self.pending_suggestion = suggestion
                self.pending_slot_index = slot_idx
                self.pending_chunks = chunks
                return suggestion

        fb = fallback_gen.generate(ctx)
        fb_text = _one_line(fb.question)
        if _normalize_question(fb_text) not in self.asked_normalized:
            self.fallback_count += 1
            suggestion = Suggestion(
                question=fb_text,
                reason=_one_line(fb.reason),
                area=fb.area,
                project=fb.project,
                evidence=list(fb.evidence),
            )
            self.pending_suggestion = suggestion
            self.pending_slot_index = slot_idx
            self.pending_chunks = chunks
            return suggestion

        suggestion = Suggestion(
            question=None,
            reason="No non-redundant question could be generated for the remaining topics.",
        )
        self.pending_suggestion = suggestion
        return suggestion

    def _classify_custom_question(self, question: str) -> tuple[Area, str | None, list[str], list[CodeChunk]]:
        q_tokens = tokens(question)
        # Match project by name or repo overlap.
        best_project: str | None = None
        best_project_score = 0
        for project in self.preparation.brief.projects:
            p_tokens = tokens(project.name) | (tokens(project.repo) if project.repo else set())
            overlap = len(q_tokens & p_tokens)
            if overlap > best_project_score:
                best_project_score = overlap
                best_project = project.name
        if best_project is None and self.pending_suggestion is not None:
            best_project = self.pending_suggestion.project
        if best_project is None and self.preparation.brief.projects:
            best_project = self.preparation.brief.projects[0].name

        # Match area by keyword overlap.
        best_area: Area = self.pending_suggestion.area if (self.pending_suggestion and self.pending_suggestion.area) else "understanding"
        best_area_score = 0
        for area, keywords in _AREA_KEYWORDS.items():
            score = len(q_tokens & keywords)
            if score > best_area_score:
                best_area_score = score
                best_area = area

        # Match JD requirements.
        matched_reqs: list[str] = []
        for req in self.preparation.requirements:
            if len(q_tokens & tokens(req.label)) >= 1:
                matched_reqs.append(req.id)

        repo = self._repo_for_project(best_project)
        chunks = self._citable_chunks(repo, question, limit=3)
        return best_area, best_project, matched_reqs, chunks

    def asked(self, question: str) -> dict:
        if self.awaiting_record:
            raise RuntimeError("Cannot call asked() again before record().")
        if self.completed:
            raise RuntimeError("Cannot call asked() after report().")
        if self.remaining_budget <= 0:
            raise RuntimeError(f"Question budget of {self.budget} exceeded.")

        cleaned = _one_line(question)
        if not cleaned:
            raise ValueError("asked(question) requires non-empty text.")

        suggested_q = self.pending_suggestion.question if self.pending_suggestion else None
        was_suggested = suggested_q is not None and _normalize_question(cleaned) == _normalize_question(suggested_q)

        if was_suggested and self.pending_suggestion is not None:
            area = self.pending_suggestion.area or "understanding"
            project = self.pending_suggestion.project
            req_ids = (
                list(self.slots[self.pending_slot_index].requirement_ids)
                if self.pending_slot_index is not None and 0 <= self.pending_slot_index < len(self.slots)
                else []
            )
            chunks = list(self.pending_chunks)
            evidence = list(self.pending_suggestion.evidence)
        else:
            area, project, req_ids, chunks = self._classify_custom_question(cleaned)
            evidence = [c.citation for c in chunks[:2]]

        turn_num = self.questions_asked + 1
        record = TurnRecord(
            turn=turn_num,
            question=cleaned,
            was_suggested=was_suggested,
            suggested_question=suggested_q,
            area=area,
            project=project,
            requirement_ids=req_ids,
            evidence=evidence,
        )
        self.turns.append(record)
        self.asked_normalized.add(_normalize_question(cleaned))
        self.covered_areas.add(area)
        if project:
            self.covered_projects.add(project)
        self.covered_requirements.update(req_ids)
        for chunk in chunks:
            self.used_chunk_ids.add(chunk.id)

        # Update slot asked_count / follow_ups without prematurely marking evidence_sufficient.
        if was_suggested and self.pending_slot_index is not None and 0 <= self.pending_slot_index < len(self.slots):
            slot = self.slots[self.pending_slot_index]
            if slot.asked_count > 0:
                slot.follow_ups += 1
            slot.asked_count += 1
            self._active_slot_index: int | None = self.pending_slot_index
        else:
            self._active_slot_index = None
            for idx, slot in enumerate(self.slots):
                if slot.asked_count == 0 and slot.area == area and (slot.project == project or slot.project is None):
                    slot.asked_count += 1
                    self._active_slot_index = idx
                    break

        self.pending_suggestion = None
        self.pending_chunks = []
        self.awaiting_record = True
        return {}

    def record(self, candidate_answer: str) -> Feedback:
        if not self.awaiting_record or not self.turns:
            raise RuntimeError("record() must be called immediately after asked().")
        if self.completed:
            raise RuntimeError("Cannot call record() after report().")

        turn_record = self.turns[-1]
        turn_record.answer = candidate_answer
        repo = self._repo_for_project(turn_record.project)
        chunks = self._citable_chunks(repo, f"{turn_record.question} {candidate_answer}", limit=3)

        prepared_repo = self.preparation.repositories.get(repo) if repo else None
        commit_context = tuple(
            f"{c.id[:10]}: {', '.join(ch.path for ch in c.changes[:3])}"
            for c in (prepared_repo.repository.commits[:4] if prepared_repo else [])
        )
        prev_turns = tuple(
            {"turn": t.turn, "area": t.area, "question": t.question, "answer": t.answer}
            for t in self.turns[:-1][-3:]
        )

        eval_ctx = EvaluationContext(
            turn=turn_record.turn,
            question=turn_record.question,
            answer=candidate_answer,
            area=turn_record.area,
            project=turn_record.project,
            repo=repo,
            requirement_ids=list(turn_record.requirement_ids),
            code_chunks=chunks,
            previous_turns=prev_turns,
            commit_context=commit_context,
        )
        evaluation = self.answer_evaluator.evaluate(eval_ctx)
        if evaluation.used_fallback:
            self.fallback_count += 1
        turn_record.claims = evaluation.claims
        turn_record.used_fallback = evaluation.used_fallback
        turn_record.raw_model_output = evaluation.raw_model_output
        turn_record.answer_quote = _answer_quote(candidate_answer)

        if evaluation.evidence_sufficient:
            self.sufficient_areas.add(turn_record.area)
        active_idx = getattr(self, "_active_slot_index", None)
        if active_idx is not None and 0 <= active_idx < len(self.slots):
            slot = self.slots[active_idx]
            slot.needs_follow_up = evaluation.needs_follow_up
            slot.evidence_sufficient = evaluation.evidence_sufficient or (slot.follow_ups >= 2)
            if slot.evidence_sufficient:
                self.sufficient_areas.add(slot.area)

        combined_evidence: list[dict | Evidence] = []
        quote = _answer_quote(candidate_answer)
        if quote is not None:
            combined_evidence.append({"type": "answer", "turn": turn_record.turn, "quote": quote})
        for ev in evaluation.evidence:
            combined_evidence.append(ev)

        # Build Feedback dict-safe evidence list using raw dict for answer ref + Evidence models.
        feedback = Feedback(
            assessment=_one_line(evaluation.assessment),
            follow_up=_one_line(evaluation.follow_up) if evaluation.follow_up else None,
            evidence=[ev for ev in evaluation.evidence],
        )
        turn_record.feedback = feedback

        # Store notes.
        self.verified_notes.extend(evaluation.verified_notes)
        self.contradicted_notes.extend(evaluation.contradicted_notes)
        self.unclear_notes.extend(evaluation.unclear_notes)

        self.awaiting_record = False
        # Attach answer evidence in the returned Feedback object via model_construct or custom dict?
        # Let's return a Feedback-compatible object that includes the answer ref in harness_dict!
        self._last_answer_quote = (turn_record.turn, quote)
        return feedback

    def notes(self) -> Notes:
        if self.awaiting_record:
            raise RuntimeError("Cannot call notes() between asked() and record().")
        return Notes(
            verified=list(self.verified_notes),
            contradicted=list(self.contradicted_notes),
            unclear=list(self.unclear_notes),
        )

    def _turn_counts(self, turns: list[TurnRecord]) -> tuple[int, int, int, list[Evidence]]:
        verified_turns = 0
        ownership_verified_turns = 0
        contradicted_turns = 0
        evidence: list[Evidence] = []
        seen: set[tuple] = set()
        for t in turns:
            has_verified = any(c.get("status") == "verified" and c.get("relevant_to_question", True) for c in t.claims)
            has_contradicted = any(c.get("status") == "contradicted" for c in t.claims)
            has_ownership_verified = has_verified and (
                t.area == "ownership" or any(c.get("status") == "verified" and c.get("claim_kind") == "ownership" for c in t.claims)
            )
            if has_verified:
                verified_turns += 1
                if has_ownership_verified:
                    ownership_verified_turns += 1
            if has_contradicted:
                contradicted_turns += 1
            if (has_verified or has_contradicted) and t.feedback is not None:
                for ev in t.feedback.evidence:
                    key = (ev.type, getattr(ev, "repo", None), getattr(ev, "path", None), getattr(ev, "start_line", None))
                    if key not in seen:
                        seen.add(key)
                        evidence.append(ev)
        return verified_turns, ownership_verified_turns, contradicted_turns, evidence

    def _derive_verdict(self, turns: list[TurnRecord]) -> tuple[str, float, list[Evidence]]:
        verified_turns, ownership_verified, contradicted_turns, evidence = self._turn_counts(turns)
        # Conservative Bayesian posterior over authorship: prior 0.50,
        # +0.18 per verified ownership turn, +0.08 per other verified turn, -0.28 per contradicted turn.
        posterior = 0.50 + 0.18 * ownership_verified + 0.08 * max(0, verified_turns - ownership_verified) - 0.28 * contradicted_turns
        posterior = max(0.0, min(1.0, round(posterior, 4)))
        # Asymmetric Bayes thresholds: L_FA=10.0, L_MC=4.0, L_INC=1.5 -> p_Author=0.625, p_NotAuthor=0.150.
        if contradicted_turns >= 2 and posterior <= 0.150 and evidence:
            return "Not Author", posterior, evidence
        if verified_turns >= 2 and ownership_verified >= 1 and contradicted_turns == 0 and posterior >= 0.625 and evidence:
            return "Author", posterior, evidence
        return "Inconclusive", posterior, evidence

    def _skill_level(self, area: Area) -> tuple[int | None, list[Evidence]]:
        area_turns = [t for t in self.turns if t.area == area]
        verified_claims = [
            c for t in area_turns for c in t.claims
            if c.get("status") == "verified" and c.get("relevant_to_question", True)
        ]
        if not verified_claims:
            return None, []
        ev: list[Evidence] = []
        seen: set[tuple] = set()
        for t in area_turns:
            if any(c.get("status") == "verified" for c in t.claims) and t.feedback is not None:
                for e in t.feedback.evidence:
                    key = (e.type, getattr(e, "repo", None), getattr(e, "path", None), getattr(e, "start_line", None))
                    if key not in seen:
                        seen.add(key)
                        ev.append(e)
        if not ev:
            return None, []
        if len(verified_claims) >= 3:
            level = 3 if area == "design_reasoning" else 2
        elif len(verified_claims) >= 2 and area == "design_reasoning":
            level = 3
        else:
            level = 2 if area != "ownership" else 1
        return level, ev

    def report(self) -> Report:
        if self.awaiting_record:
            raise RuntimeError("Cannot call report() between asked() and record().")
        self.completed = True

        verdict, posterior, overall_evidence = self._derive_verdict(self.turns)
        if verdict == "Inconclusive":
            overall_evidence = overall_evidence if overall_evidence else []

        projects: list[ProjectVerdict] = []
        for p in self.preparation.brief.projects:
            p_turns = [t for t in self.turns if t.project == p.name]
            p_verdict, _, p_ev = self._derive_verdict(p_turns)
            projects.append(ProjectVerdict(
                name=p.name,
                repo=p.repo,
                verdict=p_verdict,
                evidence=p_ev if p_verdict != "Inconclusive" else [],
            ))

        skills = {}
        for area in ("ownership", "understanding", "design_reasoning"):
            lvl, ev = self._skill_level(area)
            skills[area] = SkillScore(level=lvl, evidence=ev)

        job_fit: list[JobFitScore] = []
        for req in self.preparation.requirements:
            req_turns = [
                t for t in self.turns
                if req.id in t.requirement_ids and any(
                    c.get("status") == "verified" and c.get("relevant_to_question", True) for c in t.claims
                )
            ]
            req_ev: list[Evidence] = []
            for t in req_turns:
                if t.feedback is not None:
                    req_ev.extend(t.feedback.evidence)
            if req_turns and req_ev:
                job_fit.append(JobFitScore(requirement=req.label, level=2, evidence=req_ev))
            else:
                job_fit.append(JobFitScore(requirement=req.label, level=None, evidence=[]))

        verified_turns, ownership_verified, contradicted_turns, _ = self._turn_counts(self.turns)
        heuristics = [
            {
                "name": "authorship_posterior_author_threshold",
                "raw_value": posterior,
                "threshold": 0.625,
                "verdict": f"posterior {posterior} -> {verdict}",
                "source": "Asymmetric Bayes rule (L_FA=10.0, L_MC=4.0, L_INC=1.5; 1 - 1.5/4.0 = 0.625)",
            },
            {
                "name": "authorship_posterior_not_author_threshold",
                "raw_value": posterior,
                "threshold": 0.150,
                "verdict": f"contradicted_turns={contradicted_turns}, verdict={verdict}",
                "source": "Asymmetric Bayes rule (L_INC/L_FA = 1.5/10.0 = 0.150)",
            },
            {
                "name": "minimum_verified_turns_for_author",
                "raw_value": verified_turns,
                "threshold": 2,
                "verdict": f"ownership_verified={ownership_verified}, total_verified={verified_turns}",
                "source": "Minimum-evidence guard preventing single-turn or pure-understanding Author verdicts",
            },
        ]
        summary = (
            f"Recorded {self.questions_asked} turn(s) in {self.mode} mode: "
            f"{verified_turns} turn(s) with verified relevant claims, {ownership_verified} ownership-verified, "
            f"{contradicted_turns} contradicted. Verdict: {verdict} (posterior={posterior})."
        )
        return Report(
            verdict=verdict,
            evidence=overall_evidence if verdict != "Inconclusive" else [],
            summary=summary,
            projects=projects,
            skills=skills,
            job_fit=job_fit,
            heuristics=heuristics,
        )
