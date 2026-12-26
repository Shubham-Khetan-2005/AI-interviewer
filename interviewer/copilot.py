"""Notebook-compatible adapter for preparation and Phase 2 interview orchestration."""
from .interview.contracts import AnswerEvaluator, QuestionGenerator
from .interview.engine import InterviewSession
from .preparation.contracts import StartParams
from .preparation.engine import Preparation, PreparationEngine


class Copilot:
    def __init__(
        self,
        *,
        allow_python_fallback: bool = False,
        question_generator: QuestionGenerator | None = None,
        answer_evaluator: AnswerEvaluator | None = None,
    ):
        self.engine = PreparationEngine(allow_python_fallback=allow_python_fallback)
        self.question_generator = question_generator
        self.answer_evaluator = answer_evaluator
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
        self.session = InterviewSession(
            prepared,
            params.mode,
            question_generator=self.question_generator,
            answer_evaluator=self.answer_evaluator,
        )
        return prepared.brief.harness_dict()

    def suggest(self) -> dict:
        return self._require_session().suggest().harness_dict()

    def asked(self, question: str) -> dict:
        return self._require_session().asked(question)

    def record(self, candidate_answer: str) -> dict:
        session = self._require_session()
        feedback = session.record(candidate_answer)
        payload = feedback.harness_dict()
        turn, quote = getattr(session, "_last_answer_quote", (None, None))
        if turn is not None and quote is not None:
            payload.setdefault("evidence", []).insert(0, {"type": "answer", "turn": turn, "quote": quote})
        return payload

    def notes(self) -> dict:
        return self._require_session().notes().harness_dict()

    def report(self) -> dict:
        return self._require_session().report().harness_dict()
