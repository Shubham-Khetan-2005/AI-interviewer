"""Notebook-compatible adapter for preparation and Phase 2 interview orchestration."""
from .inference import LocalModel
from .interview.contracts import AnswerEvaluator, QuestionGenerator
from .interview.engine import InterviewSession
from .interview.llm import ReferenceAnswerEvaluator, ReferenceQuestionGenerator
from .preparation.contracts import StartParams
from .preparation.engine import Preparation, PreparationEngine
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
        params = StartParams.model_validate({
            "resume": resume, "repos": repos, "job_description": job_description,
            "build_results": build_results, "mode": mode,
        })
        prepared = self.engine.prepare(params)
        self.preparation = prepared
        if self.model is not None and hasattr(self.model, "warmup"):
            self.model.warmup()
        self.session = InterviewSession(
            prepared,
            params.mode,
            question_generator=self.question_generator,
            answer_evaluator=self.answer_evaluator,
        )
        if self.model is not None and self.precompute_slots > 0:
            self.session.precompute_top_slots(max_slots=self.precompute_slots)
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
