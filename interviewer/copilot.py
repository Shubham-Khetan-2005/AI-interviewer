"""Notebook-compatible adapter for preparation and Phase 2 interview orchestration."""
from time import monotonic

from .inference import LocalModel
from .interview.contracts import AnswerEvaluator, QuestionGenerator
from .interview.engine import InterviewSession
from .interview.llm import ReferenceAnswerEvaluator, ReferenceQuestionGenerator
from .preparation.contracts import StartParams
from .preparation.engine import Preparation, PreparationEngine
from .preparation.understanding import summarize_project_understanding
from .ranking import rank_candidates


class Copilot:
    def __init__(
        self,
        *,
        allow_python_fallback: bool = False,
        model: LocalModel | None = None,
        question_generator: QuestionGenerator | None = None,
        answer_evaluator: AnswerEvaluator | None = None,
        llm_timeout_seconds: float = 14.0,
        precompute_slots: int = 10,
    ):
        self.engine = PreparationEngine(allow_python_fallback=allow_python_fallback)
        self.model = model
        self.precompute_slots = precompute_slots
        if question_generator is not None:
            self.question_generator = question_generator
        elif model is not None:
            self.question_generator = ReferenceQuestionGenerator(model, timeout_seconds=llm_timeout_seconds)
        else:
            self.question_generator = None

        if answer_evaluator is not None:
            self.answer_evaluator = answer_evaluator
        elif model is not None:
            self.answer_evaluator = ReferenceAnswerEvaluator(model, timeout_seconds=llm_timeout_seconds)
        else:
            self.answer_evaluator = None

        self.preparation: Preparation | None = None
        self.session: InterviewSession | None = None

    def _require_session(self) -> InterviewSession:
        if self.session is None:
            raise RuntimeError("Copilot.start() must be called before interview methods.")
        return self.session

    def start(self, resume, repos, job_description, build_results, mode):
        t0 = monotonic()
        shared_deadline = t0 + 480.0
        params = StartParams.model_validate({
            "resume": resume, "repos": repos, "job_description": job_description,
            "build_results": build_results, "mode": mode,
        })
        t_prep = monotonic()
        prepared = self.engine.prepare(params)
        prep_timings: dict[str, float] = {"prepare_seconds": round(monotonic() - t_prep, 3)}
        self.preparation = prepared

        if self.model is not None and hasattr(self.model, "warmup"):
            t_warm = monotonic()
            self.model.warmup()
            prep_timings["warmup_seconds"] = round(monotonic() - t_warm, 3)

        t_und = monotonic()
        overview_sources: dict[str, str] = {}
        understanding_failures: list[str] = []
        understanding_diagnostics: dict[str, dict] = {}
        for proj in prepared.brief.projects:
            prep_repo = prepared.repositories.get(proj.repo) if proj.repo else None
            remaining_und = max(2.0, min(30.0, shared_deadline - monotonic()))
            understanding = summarize_project_understanding(
                proj,
                prep_repo,
                model=self.model if monotonic() < shared_deadline else None,
                timeout_seconds=remaining_und,
                max_tokens=512,
            )
            overview_sources[proj.name] = "llm" if understanding.used_llm else "deterministic"
            if understanding.diagnostics:
                understanding_diagnostics[proj.name] = dict(understanding.diagnostics)
            if understanding.failure_reason:
                understanding_failures.append(f"understanding_{proj.name}:{understanding.failure_reason}")
            proj.overview = understanding.overview
            seen_texts = {s.text.casefold() for s in proj.statements}
            merged = list(understanding.statements)
            for orig in proj.statements:
                if orig.text.casefold() not in {s.text.casefold() for s in merged}:
                    merged.append(orig)
            if merged:
                proj.statements = merged[:10]
            elif not seen_texts:
                proj.statements = []
        prep_timings["understanding_seconds"] = round(monotonic() - t_und, 3)

        self.session = InterviewSession(
            prepared,
            params.mode,
            question_generator=self.question_generator,
            answer_evaluator=self.answer_evaluator,
        )
        self.session.overview_sources = overview_sources
        self.session.prep_diagnostics["understanding"] = understanding_diagnostics
        self.session.prep_llm_failures.extend(understanding_failures)
        if self.model is not None and self.precompute_slots > 0 and monotonic() < shared_deadline:
            t_pre = monotonic()
            pre_budget = min(120.0, max(5.0, shared_deadline - monotonic()))
            self.session.precompute_top_slots(max_slots=self.precompute_slots, deadline_seconds=pre_budget)
            prep_timings["precompute_seconds"] = round(monotonic() - t_pre, 3)
        prep_timings["total_start_seconds"] = round(monotonic() - t0, 3)
        self.session.prep_timings = prep_timings
        return prepared.brief.harness_dict()

    def suggest(self) -> dict:
        return self._require_session().suggest().harness_dict()

    def asked(self, question: str) -> dict:
        return self._require_session().asked(question)

    def record(self, candidate_answer: str) -> dict:
        return self._require_session().record(candidate_answer).harness_dict()

    def notes(self) -> dict:
        return self._require_session().notes().harness_dict()

    def report(self) -> dict:
        return self._require_session().report().harness_dict()

    def rank(self, job_description, reports) -> dict:
        return rank_candidates(reports)
