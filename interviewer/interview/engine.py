"""Deterministic Phase 2 interview state machine and orchestration."""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath
import re
from time import monotonic

from ..preparation.assessment import ALIASES, GENERIC
from ..preparation.contracts import Area, Evidence, Mode, TextRef, Topic
from ..preparation.engine import Preparation, QUESTION_BUDGET
from ..preparation.retrieval import tokens
from ..preparation.syntax import CodeChunk
from .contracts import (
    AnswerEvaluation, AnswerEvaluator, AnswerRef, EvaluationContext, Feedback, GeneratedQuestion,
    InterviewEvidence, JobFitScore, NoteItem, Notes, ProjectVerdict, QuestionContext,
    QuestionGenerator, Report, SkillScore, Suggestion,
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


_INTERNAL_ID_RE = re.compile(r"\b(?:R\d+|C[1-5])\b[:\s-]*")


_SEMANTIC_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "what", "how", "why", "which",
    "does", "did", "you", "your", "project", "code", "implementation", "in", "on", "of", "to", "a", "an",
})


def _semantic_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if len(t) >= 3 and t not in _SEMANTIC_STOPWORDS}


def _is_semantically_similar(q1: str, q2: str) -> bool:
    if _normalize_question(q1) == _normalize_question(q2):
        return True
    t1, t2 = _semantic_tokens(q1), _semantic_tokens(q2)
    if not t1 or not t2:
        return False
    overlap = len(t1 & t2)
    return overlap >= 3 and (overlap / len(t1 | t2)) >= 0.60


def _clean_question(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = _one_line(_INTERNAL_ID_RE.sub("", text)).strip(" -:")
    if len(cleaned) < 10:
        return None
    if not cleaned.endswith("?"):
        cleaned = cleaned.rstrip(".") + "?"
    return cleaned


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


def _is_trivial_chunk(chunk: CodeChunk) -> bool:
    posix = PurePosixPath(chunk.citation.path)
    if posix.name.casefold() in {"__init__.py", "__main__.py", "setup.py"}:
        return True
    non_import_symbols = [s for s in chunk.symbols if s.kind != "import"]
    return len(non_import_symbols) == 0 and len(chunk.text.strip().splitlines()) <= 12


def _is_import_heavy(chunk: CodeChunk) -> bool:
    non_import_count = sum(1 for s in chunk.symbols if s.kind != "import")
    import_count = len(chunk.symbols) - non_import_count
    return import_count >= 3 and import_count > 2 * non_import_count


class DeterministicQuestionGenerator:
    """Model-independent question generator grounded in Preparation artifacts."""

    def generate(self, context: QuestionContext) -> GeneratedQuestion:
        project_label = context.project or "the project"
        anchor = context.code_chunks[0] if context.code_chunks else None
        location = f"{anchor.citation.path}:{anchor.citation.start_line}-{anchor.citation.end_line}" if anchor else None
        defs = [s.name for s in anchor.symbols if s.kind != "import"][:4] if anchor else []
        expected_points: tuple[str, ...] = ()
        if anchor and defs:
            expected_points = (f"{anchor.citation.path} defines {', '.join(defs)}.",)
        elif anchor:
            expected_points = (f"Reference implementation in {anchor.citation.path}:{anchor.citation.start_line}-{anchor.citation.end_line}.",)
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
            req_text = ", ".join(context.requirements) if context.requirements else "the job requirements"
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
            expected_points=expected_points,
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
    expected_points: tuple[str, ...] = ()
    claims: tuple[dict, ...] = ()
    used_fallback: bool = False
    fallback_reason: str | None = None
    raw_model_output: str | None = None
    retrieved_snippets: dict[str, dict] = field(default_factory=dict)
    retrieved_chunks: list[CodeChunk] = field(default_factory=list)
    manual_evidence_locked: bool = False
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
    exhausted: bool = False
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
        self.pending_expected_points: tuple[str, ...] = ()
        self.precomputed: dict[int, tuple[Suggestion, list[CodeChunk], tuple[str, ...]]] = {}

        self.asked_normalized: set[str] = set()
        self.asked_history: list[str] = []
        self.tested_mechanisms: set[tuple[str, str]] = set()
        self.used_chunk_ids: set[str] = set()
        self.used_paths: set[str] = set()
        self.covered_areas: set[Area] = set()
        self.sufficient_areas: set[Area] = set()
        self.covered_projects: set[str] = set()
        self.covered_requirements: set[str] = set()
        self.fallback_count: int = 0
        self.fallback_reasons: list[str] = []
        self.stopping_reason: str | None = None
        self.initial_precomputed_count: int = 0
        self.questions_consumed_from_bank: int = 0
        self.precomputed_used_fallback: set[int] = set()
        self.prep_timings: dict[str, float] = {}
        self.prep_llm_failures: list[str] = []
        self.overview_sources: dict[str, str] = {}
        self.prep_diagnostics: dict = {}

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

    def _supplement_query_from_claims(self, repo: str | None, query: str) -> tuple[str, set[str]]:
        """Expand BM25 query and surface claim-cited paths using source-grounded preparation artifacts."""
        q_tokens = {t for t in tokens(query) if len(t) >= 3} - {"what", "which", "how", "why", "does", "use", "uses", "for", "and", "the", "are"}
        if not q_tokens:
            return query, set()
        postings = getattr(self.preparation.index, "postings", {})
        scored_items: list[tuple[int, bool, set[str], list[str]]] = []
        for project in self.preparation.brief.projects:
            if repo is not None and project.repo != repo:
                continue
            for claim in project.claims:
                texts = [claim.claim]
                for ev in claim.evidence:
                    if ev.type == "resume":
                        texts.append(ev.quote)
                combined_toks = tokens(" ".join(texts))
                overlap = len(q_tokens & combined_toks)
                if overlap > 0:
                    paths = [ev.path for ev in claim.evidence if ev.type == "code"]
                    scored_items.append((overlap, claim.status == "verified", combined_toks, paths))
            for stmt in project.statements:
                stmt_toks = tokens(stmt.text)
                overlap = len(q_tokens & stmt_toks)
                if overlap > 0:
                    paths = [ev.path for ev in stmt.evidence if ev.type == "code"]
                    scored_items.append((overlap, True, stmt_toks, paths))
        if not scored_items:
            return query, set()
        scored_items.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_overlap = scored_items[0][0]
        candidate_terms: dict[str, int] = {}
        cited_paths: set[str] = set()
        for overlap, is_verified, item_toks, paths in scored_items:
            if overlap >= best_overlap or is_verified:
                cited_paths.update(paths)
            for tok in item_toks:
                if len(tok) >= 4 and tok not in q_tokens and tok in postings:
                    df = len(postings[tok])
                    if df > 0:
                        candidate_terms[tok] = min(candidate_terms.get(tok, df), df)
        # Prefer specific code terms (lowest document frequency in BM25 index) so rare identifiers aren't crowded out.
        extra_terms = sorted(candidate_terms, key=lambda t: (candidate_terms[t], t))[:16]
        augmented = f"{query} {' '.join(extra_terms)}".strip() if extra_terms else query
        return augmented, cited_paths

    def _citable_chunks(
        self,
        repo: str | None,
        query: str,
        limit: int = 3,
        *,
        prefer_unused: bool = True,
        seed_chunks: list[CodeChunk] | None = None,
    ) -> list[CodeChunk]:
        base_hits = self.preparation.index.search(query, repo=repo, limit=max(limit * 8, 25))
        aug_query, claim_paths = self._supplement_query_from_claims(repo, query)
        aug_hits = (
            self.preparation.index.search(aug_query, repo=repo, limit=max(limit * 8, 25))
            if aug_query != query
            else []
        )
        fused: dict[str, tuple[CodeChunk, float]] = {}
        for chunk, score in base_hits:
            fused[chunk.id] = (chunk, score * 1.2)
        for chunk, score in aug_hits:
            if chunk.id in fused:
                prev_chunk, prev_score = fused[chunk.id]
                fused[chunk.id] = (prev_chunk, prev_score + score * 0.6)
            else:
                fused[chunk.id] = (chunk, score * 0.7)

        citable: list[tuple[CodeChunk, float]] = []
        for chunk, score in fused.values():
            prepared_repo = self.preparation.repositories.get(chunk.citation.repo)
            if prepared_repo is None or prepared_repo.repository.reference != "main":
                continue
            novelty_penalty = 0.0
            if prefer_unused:
                if chunk.id in self.used_chunk_ids:
                    novelty_penalty += 8.0
                elif chunk.citation.path in self.used_paths:
                    novelty_penalty += 6.0
            claim_bonus = 1.5 if chunk.citation.path in claim_paths and not _is_test_path(chunk.citation.path) else 0.0
            citable.append((chunk, score + claim_bonus - novelty_penalty))
        # Keep non-test implementation code prioritized, preserving BM25 relevance (-adjusted_score).
        citable.sort(key=lambda item: (
            _is_test_path(item[0].citation.path),
            _is_trivial_chunk(item[0]) if prefer_unused else False,
            _is_import_heavy(item[0]),
            -item[1],
            item[0].id,
        ))
        selected = [chunk for chunk, _score in citable[:limit]]
        if seed_chunks:
            selected_ids = {c.id for c in selected}
            for sc in seed_chunks:
                if sc.id not in selected_ids and len(selected) < limit:
                    selected.append(sc)
                    selected_ids.add(sc.id)
        return selected[:limit]

    def _should_stop_ai_only(self) -> bool:
        if self.mode != "ai_only":
            return False
        if self.questions_asked < MIN_AI_ONLY_TURNS:
            return False
        all_areas_sufficient = all(area in self.sufficient_areas for area in ALL_AREAS)
        if not all_areas_sufficient:
            return False
        citable_projects = {p.name for p in self.preparation.brief.projects if p.repo}
        if citable_projects and not citable_projects.issubset(self.covered_projects):
            return False
        # Do not stop early if any active slot still has an unresolved follow-up within cap.
        if any(s.needs_follow_up and not s.exhausted and s.follow_ups < 2 for s in self.slots):
            return False
        return True

    def _is_duplicate_question(self, candidate_q: str) -> bool:
        norm = _normalize_question(candidate_q)
        if norm in self.asked_normalized:
            return True
        return any(_is_semantically_similar(candidate_q, prev) for prev in self.asked_history)

    def _next_slot_index(self) -> int | None:
        citable_projects = sorted({p.name for p in self.preparation.brief.projects if p.repo})
        project_counts = Counter(t.project for t in self.turns if t.project in citable_projects)
        target_per_project = min(3, max(1, self.budget // len(citable_projects))) if len(citable_projects) >= 2 else 0
        proj_reserve = sum(max(0, target_per_project - project_counts.get(p, 0)) for p in citable_projects)
        uncovered_projects = set(citable_projects) - self.covered_projects
        uncovered_areas = set(ALL_AREAS) - self.covered_areas
        reserve = max(len(uncovered_projects) + len(uncovered_areas), proj_reserve)

        # 1. Follow up on the most recent turn only when genuinely needed AND budget reserves balanced project/area coverage.
        if self.turns and self.pending_slot_index is not None and self.remaining_budget > reserve:
            last_turn = self.turns[-1]
            slot = self.slots[self.pending_slot_index] if 0 <= self.pending_slot_index < len(self.slots) else None
            min_proj = min((project_counts.get(p, 0) for p in citable_projects), default=0)
            slot_proj_count = project_counts.get(slot.project or "", 0) if slot else 0
            if (
                slot is not None
                and not slot.exhausted
                and slot.needs_follow_up
                and (last_turn.feedback is not None and last_turn.feedback.follow_up is not None)
                and slot.follow_ups < 2
                and (len(citable_projects) < 2 or slot_proj_count <= min_proj + 1)
            ):
                return self.pending_slot_index
        # 2. Prioritize unasked slots on under-covered citable projects (lowest asked count first).
        if citable_projects:
            unasked_proj_slots = [
                (project_counts.get(slot.project or "", 0), slot.area in self.sufficient_areas, idx)
                for idx, slot in enumerate(self.slots)
                if slot.asked_count == 0
                and slot.project in citable_projects
                and project_counts.get(slot.project, 0) < max(target_per_project, 1)
            ]
            if unasked_proj_slots:
                unasked_proj_slots.sort()
                return unasked_proj_slots[0][2]
        # 3. Prioritize unasked slots in areas without sufficient evidence yet.
        for idx, slot in enumerate(self.slots):
            if slot.asked_count == 0 and slot.area not in self.sufficient_areas:
                return idx
        # 4. Any remaining unasked slot (covering JD requirements / secondary topics).
        for idx, slot in enumerate(self.slots):
            if slot.asked_count == 0:
                return idx
        # 5. Revisit slots that lack sufficient evidence and have not hit the follow-up cap.
        revisit_candidates = [
            (project_counts.get(slot.project or "", 0), slot.follow_ups, idx)
            for idx, slot in enumerate(self.slots)
            if not slot.evidence_sufficient and not slot.exhausted and slot.follow_ups < 2
        ]
        if revisit_candidates:
            revisit_candidates.sort()
            return revisit_candidates[0][2]
        return None

    def suggest(self) -> Suggestion:
        if self.awaiting_record:
            raise RuntimeError("Cannot call suggest() after asked() before record().")
        if self.completed:
            raise RuntimeError("Cannot call suggest() after report().")
        if self.pending_suggestion is not None:
            return self.pending_suggestion

        if self.remaining_budget <= 0:
            self.stopping_reason = f"budget_exhausted_{self.budget}"
            suggestion = Suggestion(
                question=None,
                reason=f"The {self.budget}-question interview budget has been reached.",
            )
            self.pending_suggestion = suggestion
            return suggestion

        if self._should_stop_ai_only():
            self.stopping_reason = "ai_only_sufficient_evidence"
            suggestion = Suggestion(
                question=None,
                reason="Sufficient evidence collected across all skill areas and projects.",
            )
            self.pending_suggestion = suggestion
            return suggestion

        slot_idx = self._next_slot_index()
        if slot_idx is None:
            if self.mode == "ai_only" and self._should_stop_ai_only():
                suggestion = Suggestion(
                    question=None,
                    reason="Sufficient evidence collected across all skill areas and projects.",
                )
                self.pending_suggestion = suggestion
                return suggestion
            # Synthesize a targeted slot on the least-covered citable project and an area needing evidence.
            uncovered_area = next((a for a in ALL_AREAS if a not in self.sufficient_areas), ALL_AREAS[self.questions_asked % len(ALL_AREAS)])
            citable_projects = [p.name for p in self.preparation.brief.projects if p.repo]
            proj_counts = Counter(t.project for t in self.turns if t.project)
            unexplored_proj = (
                min(citable_projects, key=lambda p: (proj_counts.get(p, 0), p))
                if citable_projects
                else (self.preparation.brief.projects[0].name if self.preparation.brief.projects else None)
            )
            slot = PlanSlot(area=uncovered_area, focus=f"Probe {uncovered_area} on an untested module", project=unexplored_proj)
            self.slots.append(slot)
            slot_idx = len(self.slots) - 1

        slot = self.slots[slot_idx]
        if slot_idx in self.precomputed and not (slot.asked_count > 0 and slot.follow_ups < 2):
            pre_sugg, pre_chunks, pre_points = self.precomputed.pop(slot_idx)
            used_prep_fb = slot_idx in self.precomputed_used_fallback
            self.precomputed_used_fallback.discard(slot_idx)
            if pre_sugg.question and not self._is_duplicate_question(pre_sugg.question):
                self.questions_consumed_from_bank += 1
                if used_prep_fb:
                    self.fallback_count += 1
                    self.fallback_reasons.append(f"suggest_turn_{self.questions_asked + 1}:prep_fallback")
                self.pending_suggestion = pre_sugg
                self.pending_slot_index = slot_idx
                self.pending_chunks = pre_chunks
                self.pending_expected_points = pre_points
                return pre_sugg
        repo = self._repo_for_project(slot.project)
        query = " ".join(part for part in [slot.focus, slot.project or "", *slot.requirement_ids] if part)
        is_follow_up = slot.asked_count > 0 and slot.follow_ups < 2
        last_turn = self.turns[-1] if self.turns else None
        seed_chunks = list(last_turn.retrieved_chunks) if (is_follow_up and last_turn) else None
        chunks = self._citable_chunks(
            repo, query, limit=3, prefer_unused=not is_follow_up, seed_chunks=seed_chunks
        )
        evidence: list[Evidence] = [c.citation for c in chunks[:2]] or list(slot.evidence[:2])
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
                    self.fallback_reasons.append(f"suggest_turn_{self.questions_asked + 1}:llm_fallback")
            q_text = _clean_question(generated.question)
            if q_text and not self._is_duplicate_question(q_text):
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
                self.pending_expected_points = tuple(generated.expected_points)
                return suggestion

        # Try any unused precomputed question from the prepared bank before deterministic fallback (preferring slot.project).
        ordered_pre = sorted(
            list(self.precomputed.items()),
            key=lambda item: (item[1][0].project != slot.project, item[0]),
        )
        for pre_idx, (pre_sugg, pre_chunks, pre_points) in ordered_pre:
            if pre_sugg.question and not self._is_duplicate_question(pre_sugg.question):
                self.precomputed.pop(pre_idx)
                used_prep_fb = pre_idx in self.precomputed_used_fallback
                self.precomputed_used_fallback.discard(pre_idx)
                self.questions_consumed_from_bank += 1
                if used_prep_fb:
                    self.fallback_count += 1
                    self.fallback_reasons.append(f"suggest_turn_{self.questions_asked + 1}:prep_fallback")
                self.pending_suggestion = pre_sugg
                self.pending_slot_index = pre_idx
                self.pending_chunks = pre_chunks
                self.pending_expected_points = pre_points
                return pre_sugg

        fb = fallback_gen.generate(ctx)
        fb_text = _clean_question(fb.question) or _one_line(fb.question)
        if not self._is_duplicate_question(fb_text):
            self.fallback_count += 1
            self.fallback_reasons.append(f"suggest_turn_{self.questions_asked + 1}:deterministic_slot")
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
            self.pending_expected_points = tuple(fb.expected_points)
            return suggestion

        # Pick an unexplored file, chunk, symbol, or commit across citable projects, enforcing duplicate checks.
        candidate_projects = [slot.project] + [
            p.name for p in self.preparation.brief.projects if p.repo and p.name != slot.project
        ]
        alt_q: str | None = None
        alt_ev: list[Evidence] = list(evidence)
        pending_alt_chunks: list[CodeChunk] = chunks
        alt_proj = slot.project
        for cand_proj in candidate_projects:
            cand_repo = self._repo_for_project(cand_proj)
            prep_repo = self.preparation.repositories.get(cand_repo) if cand_repo else None
            if prep_repo is None or prep_repo.repository.reference != "main":
                continue
            pool = sorted(
                prep_repo.chunks,
                key=lambda c: (
                    (cand_proj or "", c.citation.path) in self.tested_mechanisms,
                    c.id in self.used_chunk_ids,
                    _is_test_path(c.citation.path),
                    _is_trivial_chunk(c),
                    _is_import_heavy(c),
                    c.citation.path,
                    c.citation.start_line,
                ),
            )
            for alt_chunk in pool:
                loc = f"{alt_chunk.citation.path}:{alt_chunk.citation.start_line}-{alt_chunk.citation.end_line}"
                defs = [s.name for s in alt_chunk.symbols if s.kind != "import"][:2]
                target_label = ", ".join(defs) if defs else alt_chunk.citation.path
                templates = (
                    f"In {cand_proj or 'this project'}, how does {target_label} in {loc} handle edge cases or failures?",
                    f"In {cand_proj or 'this project'}, walk through the control flow inside {target_label} ({loc}).",
                    f"In {cand_proj or 'this project'}, why did you design {target_label} in {loc} that way?",
                )
                chosen = next((t for t in templates if not self._is_duplicate_question(t)), None)
                if chosen is not None:
                    alt_q = chosen
                    alt_ev = [alt_chunk.citation]
                    pending_alt_chunks = [alt_chunk]
                    alt_proj = cand_proj
                    break
            if alt_q is not None:
                break
            for commit in prep_repo.repository.commits:
                if not commit.changes:
                    continue
                ch_path = commit.changes[0].path
                c_q = f"In {cand_proj or 'this project'}, what change did you make in commit {commit.id[:10]} affecting {ch_path}?"
                if not self._is_duplicate_question(c_q):
                    from ..preparation.contracts import CommitRef
                    alt_q = c_q
                    alt_ev = [CommitRef(repo=cand_repo, commit=commit.id)] if cand_repo else list(evidence)
                    alt_proj = cand_proj
                    break
            if alt_q is not None:
                break
        if alt_q is None:
            alt_q = f"In {slot.project or 'this project'}, what concrete bug or failure mode shaped turn {self.questions_asked + 1}?"
        self.fallback_count += 1
        self.fallback_reasons.append(f"suggest_turn_{self.questions_asked + 1}:varied_mechanism_fallback")
        suggestion = Suggestion(
            question=alt_q,
            reason=f"Probe an untested mechanism for {slot.area} within remaining {self.remaining_budget}-question budget.",
            area=slot.area,
            project=alt_proj,
            evidence=alt_ev,
        )
        self.pending_suggestion = suggestion
        self.pending_slot_index = slot_idx
        self.pending_chunks = pending_alt_chunks
        self.pending_expected_points = ()
        return suggestion

    def precompute_top_slots(self, max_slots: int = 10, *, deadline_seconds: float = 120.0) -> int:
        if max_slots <= 0:
            return 0
        deadline = monotonic() + deadline_seconds
        det_gen = DeterministicQuestionGenerator()
        banked_contexts: list[tuple[int, QuestionContext, list[CodeChunk]]] = []
        pre_questions: list[str] = []
        saved_paths = set(self.used_paths)
        try:
            # Phase 1: Populate a diverse deterministic bank first so every planned slot has
            # a code-grounded, semantically non-redundant question and synchronized evidence.
            for idx, slot in enumerate(self.slots):
                if len(banked_contexts) >= max_slots:
                    break
                if idx in self.precomputed or slot.asked_count > 0:
                    continue
                repo = self._repo_for_project(slot.project)
                query = " ".join(part for part in [slot.focus, slot.project or "", *slot.requirement_ids] if part)
                chunks = self._citable_chunks(repo, query, limit=3, prefer_unused=True)
                if chunks:
                    # Only mark the primary anchor chunk path during precomputation to encourage cross-module spread.
                    self.used_paths.add(chunks[0].citation.path)
                evidence: list[Evidence] = [c.citation for c in chunks[:2]] or list(slot.evidence[:2])
                project_brief = next((p for p in self.preparation.brief.projects if p.name == slot.project), None)
                open_claims = tuple(c.claim for c in project_brief.claims if c.status == "unverifiable") if project_brief else ()
                req_labels = tuple(
                    r.label for r in self.preparation.requirements
                    if not slot.requirement_ids or r.id in slot.requirement_ids
                )
                ctx = QuestionContext(
                    turn_number=len(banked_contexts) + 1,
                    remaining_budget=self.budget - len(banked_contexts),
                    mode=self.mode,
                    area=slot.area,
                    project=slot.project,
                    repo=repo,
                    focus=slot.focus,
                    requirement_ids=list(slot.requirement_ids),
                    code_chunks=chunks,
                    evidence=evidence,
                    asked_questions=tuple(pre_questions[-5:]),
                    project_overview=project_brief.overview if project_brief else None,
                    project_build_status=project_brief.build_status if project_brief else None,
                    open_claims=open_claims,
                    requirements=req_labels,
                    timeout_seconds=12.0,
                )
                det_q = det_gen.generate(ctx)
                cleaned_det = _clean_question(det_q.question)
                if not cleaned_det:
                    continue
                det_sugg = Suggestion(
                    question=cleaned_det,
                    reason=_one_line(det_q.reason),
                    area=det_q.area,
                    project=det_q.project,
                    evidence=list(det_q.evidence),
                )
                self.precomputed[idx] = (det_sugg, chunks, tuple(det_q.expected_points))
                if not isinstance(self.question_generator, DeterministicQuestionGenerator):
                    self.precomputed_used_fallback.add(idx)
                pre_questions.append(cleaned_det)
                banked_contexts.append((idx, ctx, chunks))

            # Phase 2: Refine banked slots with the LLM within deadline, retaining deterministic entries on failure.
            if not isinstance(self.question_generator, DeterministicQuestionGenerator):
                consecutive_failures = 0
                for idx, base_ctx, chunks in banked_contexts:
                    if consecutive_failures >= 3 or monotonic() >= deadline:
                        if monotonic() >= deadline:
                            self.prep_llm_failures.append(f"slot_{idx}_{base_ctx.area}:precompute_deadline_reached")
                        break
                    other_qs = [
                        self.precomputed[k][0].question or ""
                        for k in self.precomputed
                        if k != idx and self.precomputed[k][0].question
                    ]
                    llm_ctx = QuestionContext(
                        turn_number=base_ctx.turn_number,
                        remaining_budget=base_ctx.remaining_budget,
                        mode=base_ctx.mode,
                        area=base_ctx.area,
                        project=base_ctx.project,
                        repo=base_ctx.repo,
                        focus=base_ctx.focus,
                        requirement_ids=base_ctx.requirement_ids,
                        code_chunks=base_ctx.code_chunks,
                        evidence=base_ctx.evidence,
                        asked_questions=tuple(other_qs[-5:]),
                        project_overview=base_ctx.project_overview,
                        project_build_status=base_ctx.project_build_status,
                        open_claims=base_ctx.open_claims,
                        requirements=base_ctx.requirements,
                        timeout_seconds=min(12.0, max(1.0, deadline - monotonic())),
                    )
                    generated = self.question_generator.generate(llm_ctx)
                    if generated.used_fallback:
                        consecutive_failures += 1
                        reason = generated.fallback_reason or "llm_fallback"
                        self.prep_llm_failures.append(f"slot_{idx}_{base_ctx.area}:{reason}")
                        continue
                    cleaned_q = _clean_question(generated.question)
                    if not cleaned_q or any(
                        _normalize_question(cleaned_q) == _normalize_question(q) or _is_semantically_similar(cleaned_q, q)
                        for q in other_qs
                    ):
                        self.prep_llm_failures.append(f"slot_{idx}_{base_ctx.area}:duplicate_or_empty_llm_question")
                        continue
                    consecutive_failures = 0
                    self.precomputed_used_fallback.discard(idx)
                    sugg = Suggestion(
                        question=cleaned_q,
                        reason=_one_line(generated.reason),
                        area=generated.area,
                        project=generated.project,
                        evidence=list(generated.evidence) or list(base_ctx.evidence),
                    )
                    self.precomputed[idx] = (sugg, chunks, tuple(generated.expected_points))
        finally:
            self.used_paths = saved_paths
        self.initial_precomputed_count = max(self.initial_precomputed_count, len(self.precomputed))
        return len(self.precomputed)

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
        chunks = self._citable_chunks(repo, question, limit=3, prefer_unused=False)
        return best_area, best_project, matched_reqs, chunks

    def _primary_question_chunks(
        self,
        question: str,
        chunks: list[CodeChunk],
        evidence: list[Evidence],
    ) -> list[CodeChunk]:
        if not chunks:
            return []
        ev_paths = {ev.path for ev in evidence if ev.type == "code"}
        q_tokens = _semantic_tokens(question)
        scored: list[tuple[bool, int, CodeChunk]] = []
        for idx, ch in enumerate(chunks):
            sym_toks = {t for s in ch.symbols if s.kind != "import" for t in tokens(s.name)}
            path_toks = tokens(ch.citation.path)
            overlap = len(q_tokens & (sym_toks | path_toks))
            scored.append((ch.citation.path in ev_paths or idx == 0, overlap, ch))
        scored.sort(key=lambda item: (-item[1], not item[0]))
        return [scored[0][2]]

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
            expected_points=self.pending_expected_points if was_suggested else (),
            retrieved_chunks=list(chunks),
        )
        self.turns.append(record)
        self.asked_normalized.add(_normalize_question(cleaned))
        self.asked_history.append(cleaned)
        self.covered_areas.add(area)
        if project:
            self.covered_projects.add(project)
        self.covered_requirements.update(req_ids)
        for chunk in self._primary_question_chunks(cleaned, chunks, evidence):
            self.used_chunk_ids.add(chunk.id)
            self.used_paths.add(chunk.citation.path)
            self.tested_mechanisms.add((project or "", chunk.citation.path))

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
        self.pending_expected_points = ()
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
        if turn_record.manual_evidence_locked:
            chunks = list(turn_record.retrieved_chunks)
        else:
            # Retrieve using turn_record.question (not candidate_answer) so wrong/off-topic answers
            # cannot hijack retrieval, and always retain the chunks used to prepare the question.
            retained = list(turn_record.retrieved_chunks)
            extra = self._citable_chunks(
                repo,
                turn_record.question,
                limit=3,
                prefer_unused=False,
            )
            seen_ids = {c.id for c in retained}
            chunks = list(retained)
            for c in extra:
                if c.id not in seen_ids and len(chunks) < 3:
                    chunks.append(c)
                    seen_ids.add(c.id)
            chunks = chunks[:3]
            turn_record.retrieved_chunks = chunks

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
            expected_points=turn_record.expected_points,
            previous_turns=prev_turns,
            commit_context=commit_context,
        )
        evaluation = self.answer_evaluator.evaluate(eval_ctx)
        if evaluation.used_fallback:
            self.fallback_count += 1
            self.fallback_reasons.append(f"record_turn_{turn_record.turn}:{evaluation.fallback_reason or 'eval_fallback'}")
        turn_record.claims = evaluation.claims
        turn_record.used_fallback = evaluation.used_fallback
        turn_record.fallback_reason = evaluation.fallback_reason
        turn_record.raw_model_output = evaluation.raw_model_output
        turn_record.retrieved_snippets = dict(evaluation.retrieved_snippets)
        turn_record.answer_quote = _answer_quote(candidate_answer)

        if evaluation.evidence_sufficient:
            self.sufficient_areas.add(turn_record.area)
        active_idx = getattr(self, "_active_slot_index", None)
        if active_idx is not None and 0 <= active_idx < len(self.slots):
            slot = self.slots[active_idx]
            slot.needs_follow_up = evaluation.needs_follow_up
            # Follow-up cap marks slot exhausted so we move on, NEVER falsely marking evidence_sufficient!
            slot.evidence_sufficient = evaluation.evidence_sufficient
            if slot.follow_ups >= 2:
                slot.exhausted = True
            if slot.evidence_sufficient:
                self.sufficient_areas.add(slot.area)

        quote = _answer_quote(candidate_answer)
        turn_record.answer_quote = quote
        feedback_evidence: list[InterviewEvidence] = []
        if quote is not None:
            feedback_evidence.append(AnswerRef(turn=turn_record.turn, quote=quote))
        feedback_evidence.extend(evaluation.evidence)

        feedback = Feedback(
            assessment=_one_line(evaluation.assessment),
            follow_up=_one_line(evaluation.follow_up) if evaluation.follow_up else None,
            evidence=feedback_evidence,
        )
        turn_record.feedback = feedback

        # Attach AnswerRef to every verified and contradicted note so notes() has both answer and code evidence.
        answer_ref = AnswerRef(turn=turn_record.turn, quote=quote) if quote is not None else None
        for note in evaluation.verified_notes:
            ev = ([answer_ref] + list(note.evidence)) if answer_ref is not None else list(note.evidence)
            self.verified_notes.append(NoteItem(text=note.text, evidence=ev))
        for note in evaluation.contradicted_notes:
            ev = ([answer_ref] + list(note.evidence)) if answer_ref is not None else list(note.evidence)
            self.contradicted_notes.append(NoteItem(text=note.text, evidence=ev))
        self.unclear_notes.extend(evaluation.unclear_notes)

        self.awaiting_record = False
        return feedback

    def notes(self) -> Notes:
        if self.awaiting_record:
            raise RuntimeError("Cannot call notes() between asked() and record().")
        return Notes(
            verified=list(self.verified_notes),
            contradicted=list(self.contradicted_notes),
            unclear=list(self.unclear_notes),
        )

    def _dedupe_evidence(self, turns: list[TurnRecord], *, include_statuses: set[str]) -> list[InterviewEvidence]:
        evidence: list[InterviewEvidence] = []
        seen: set[tuple] = set()
        for t in turns:
            if t.feedback is None:
                continue
            if not any(c.get("status") in include_statuses for c in t.claims):
                continue
            for ev in t.feedback.evidence:
                key = (
                    ev.type,
                    getattr(ev, "repo", None),
                    getattr(ev, "path", None),
                    getattr(ev, "start_line", None),
                    getattr(ev, "turn", None),
                    getattr(ev, "quote", None),
                )
                if key not in seen:
                    seen.add(key)
                    evidence.append(ev)
        return evidence

    def _turn_counts(self, turns: list[TurnRecord]) -> tuple[int, int, int, list[InterviewEvidence]]:
        verified_turns = 0
        ownership_verified_claims = 0
        contradicted_turns = 0
        for t in turns:
            has_verified = any(
                c.get("status") == "verified" and c.get("relevant_to_question", True) and c.get("evidence_count", 0) > 0
                for c in t.claims
            )
            ownership_claims = sum(
                1 for c in t.claims
                if (
                    c.get("status") == "verified"
                    and c.get("relevant_to_question", True)
                    and c.get("claim_kind") == "ownership"
                    and c.get("evidence_count", 0) > 0
                )
            )
            has_contradicted = any(c.get("status") == "contradicted" and c.get("evidence_count", 0) > 0 for c in t.claims)
            if has_verified:
                verified_turns += 1
            ownership_verified_claims += ownership_claims
            if has_contradicted:
                contradicted_turns += 1
        evidence = self._dedupe_evidence(turns, include_statuses={"verified", "contradicted"})
        return verified_turns, ownership_verified_claims, contradicted_turns, evidence

    def _has_both_repo_and_answer(self, evidence: list[InterviewEvidence]) -> bool:
        has_repo = any(ev.type in {"code", "commit", "build"} for ev in evidence)
        has_answer = any(ev.type == "answer" for ev in evidence)
        return has_repo and has_answer

    def _derive_verdict(self, turns: list[TurnRecord], *, require_project_coverage: bool = False) -> tuple[str, list[InterviewEvidence]]:
        verified_turns, ownership_claims, contradicted_turns, evidence = self._turn_counts(turns)
        if not self._has_both_repo_and_answer(evidence):
            return "Inconclusive", []
        # Conservative evidence-based authorship rules:
        # 1. A candidate cannot receive Not Author solely for getting technical questions wrong:
        #    require >= 2 contradicted turns, 0 verified turns, 0 verified ownership claims,
        #    AND at least 1 contradicted turn on an ownership-probed question.
        # 2. Author requires >= 1 verified ownership claim, >= 2 verified turns, 0 contradicted turns,
        #    and meaningful coverage across citable projects when multiple projects exist.
        # 3. Any mixed, partial, or knowledge-only evidence remains Inconclusive.
        contradicted_ownership_turns = sum(
            1 for t in turns
            if t.area == "ownership" and any(c.get("status") == "contradicted" and c.get("evidence_count", 0) > 0 for c in t.claims)
        )
        if contradicted_turns >= 2 and verified_turns == 0 and ownership_claims == 0 and contradicted_ownership_turns >= 1:
            return "Not Author", evidence
        if ownership_claims >= 1 and verified_turns >= 2 and contradicted_turns == 0:
            if require_project_coverage:
                citable_projects = {p.name for p in self.preparation.brief.projects if p.repo}
                verified_projects = {
                    t.project
                    for t in turns
                    if t.project in citable_projects
                    and any(
                        c.get("status") == "verified"
                        and c.get("relevant_to_question", True)
                        and c.get("evidence_count", 0) > 0
                        for c in t.claims
                    )
                }
                if len(citable_projects) >= 2 and len(verified_projects) < 2:
                    return "Inconclusive", []
            return "Author", evidence
        return "Inconclusive", []

    def _level_from_claims(self, turns: list[TurnRecord]) -> tuple[int | None, list[InterviewEvidence]]:
        levels = [
            int(c["demonstrated_level"])
            for t in turns
            for c in t.claims
            if (
                c.get("status") == "verified"
                and c.get("relevant_to_question", True)
                and c.get("evidence_count", 0) > 0
                and c.get("demonstrated_level") in {1, 2, 3, 4}
            )
        ]
        if not levels:
            return None, []
        ev = self._dedupe_evidence(turns, include_statuses={"verified"})
        if not self._has_both_repo_and_answer(ev):
            return None, []
        return max(levels), ev

    def _skill_level(self, area: Area) -> tuple[int | None, list[InterviewEvidence]]:
        area_turns = [t for t in self.turns if t.area == area]
        return self._level_from_claims(area_turns)

    def _turn_supports_requirement(self, turn: TurnRecord, req) -> bool:
        if not any(
            c.get("status") == "verified"
            and c.get("relevant_to_question", True)
            and c.get("evidence_count", 0) > 0
            for c in turn.claims
        ):
            return False
        label = req.label.casefold()
        vocab = set(tokens(label)) - GENERIC
        for phrase, aliases in ALIASES.items():
            if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", label):
                vocab.update(alias.casefold() for alias in aliases)
        repo = self._repo_for_project(turn.project)
        prep_repo = self.preparation.repositories.get(repo) if repo else None
        repo_matched_req = prep_repo is not None and any(m.requirement.id == req.id for m in prep_repo.matches)
        if req.id in turn.requirement_ids and repo_matched_req:
            return True
        if not vocab:
            return req.id in turn.requirement_ids
        ev_tokens = set(tokens(turn.question)) | set(tokens(turn.answer))
        for ch in turn.retrieved_chunks[:2]:
            ev_tokens.update(tokens(ch.keywords))
        for c in turn.claims:
            if c.get("status") == "verified":
                ev_tokens.update(tokens(c.get("candidate_quote", "")))
                ev_tokens.update(tokens(c.get("code_observation", "")))
        return bool(vocab & ev_tokens) and (repo_matched_req or len(vocab & tokens(turn.answer + " " + turn.question)) >= 1)

    def report(self) -> Report:
        if self.awaiting_record:
            raise RuntimeError("Cannot call report() between asked() and record().")
        self.completed = True
        if self.stopping_reason is None:
            if self.questions_asked >= self.budget:
                self.stopping_reason = f"budget_exhausted_{self.budget}"
            else:
                self.stopping_reason = "interview_completed"

        verdict, overall_evidence = self._derive_verdict(self.turns, require_project_coverage=True)

        projects: list[ProjectVerdict] = []
        for p in self.preparation.brief.projects:
            p_turns = [t for t in self.turns if t.project == p.name]
            p_verdict, p_ev = self._derive_verdict(p_turns)
            projects.append(ProjectVerdict(
                name=p.name,
                repo=p.repo,
                verdict=p_verdict,
                evidence=p_ev,
            ))

        skills = {}
        for area in ("ownership", "understanding", "design_reasoning"):
            lvl, ev = self._skill_level(area)
            skills[area] = SkillScore(level=lvl, evidence=ev)

        job_fit: list[JobFitScore] = []
        for req in self.preparation.requirements:
            req_turns = [t for t in self.turns if self._turn_supports_requirement(t, req)]
            lvl, req_ev = self._level_from_claims(req_turns)
            job_fit.append(JobFitScore(requirement=req.label, level=lvl, evidence=req_ev))

        verified_turns, ownership_claims, contradicted_turns, _ = self._turn_counts(self.turns)
        heuristics = [
            {
                "name": "min_verified_ownership_claims_for_author",
                "raw_value": ownership_claims,
                "threshold": 1,
                "verdict": f"ownership_claims={ownership_claims} -> {verdict}",
                "source": "Conservative ownership rule: technical knowledge alone does not prove authorship",
            },
            {
                "name": "min_verified_turns_for_author",
                "raw_value": verified_turns,
                "threshold": 2,
                "verdict": f"verified_turns={verified_turns} -> {verdict}",
                "source": "Minimum-evidence guard preventing single-turn Author verdicts",
            },
            {
                "name": "min_contradicted_turns_for_not_author",
                "raw_value": contradicted_turns,
                "threshold": 2,
                "verdict": f"contradicted_turns={contradicted_turns}, ownership_claims={ownership_claims} -> {verdict}",
                "source": "Asymmetric risk guard: false accusations cost more than missed cheaters",
            },
        ]
        summary = (
            f"Recorded {self.questions_asked} turn(s) in {self.mode} mode: "
            f"{verified_turns} turn(s) with verified relevant claims, {ownership_claims} verified ownership claim(s), "
            f"{contradicted_turns} contradicted turn(s). Verdict: {verdict}."
        )
        return Report(
            verdict=verdict,
            evidence=overall_evidence,
            summary=summary,
            projects=projects,
            skills=skills,
            job_fit=job_fit,
            heuristics=heuristics,
        )
