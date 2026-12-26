"""Notebook-compatible adapter for preparation and Phase 2 interview orchestration."""
from .inference import LocalModel
from .interview.contracts import AnswerEvaluator, QuestionGenerator
from .interview.engine import InterviewSession
from .interview.llm import LLMAnswerEvaluator, LLMQuestionGenerator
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
    ):
        self.engine = PreparationEngine(allow_python_fallback=allow_python_fallback)
        self.model = model
        if question_generator is not None:
            self.question_generator = question_generator
        elif model is not None:
            self.question_generator = LLMQuestionGenerator(model, timeout_seconds=llm_timeout_seconds)
        else:
            self.question_generator = None

        if answer_evaluator is not None:
            self.answer_evaluator = answer_evaluator
        elif model is not None:
            self.answer_evaluator = LLMAnswerEvaluator(model, timeout_seconds=llm_timeout_seconds)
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
        session = self._require_session()
        payload = session.report().harness_dict()
        # Attach valid answer evidence from turns that contributed verified/contradicted claims.
        answer_refs = [
            {"type": "answer", "turn": t.turn, "quote": t.answer_quote}
            for t in session.turns
            if t.answer_quote and any(c.get("status") in {"verified", "contradicted"} for c in t.claims)
        ]
        if payload["verdict"] != "Inconclusive" and answer_refs:
            payload["evidence"] = answer_refs[:3] + payload["evidence"]
        for area in ("ownership", "understanding", "design_reasoning"):
            skill = payload["skills"][area]
            if skill["level"] is not None:
                area_refs = [
                    {"type": "answer", "turn": t.turn, "quote": t.answer_quote}
                    for t in session.turns
                    if t.area == area and t.answer_quote and any(c.get("status") == "verified" for c in t.claims)
                ]
                skill["evidence"] = area_refs[:2] + skill["evidence"]
        return payload

    def rank(self, job_description, reports) -> dict:
        return rank_candidates(reports)
