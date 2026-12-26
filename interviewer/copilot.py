"""Notebook-compatible adapter for the implemented preparation method."""
from .preparation.contracts import StartParams
from .preparation.engine import Preparation, PreparationEngine


class Copilot:
    def __init__(self, *, allow_python_fallback: bool = False):
        self.engine = PreparationEngine(allow_python_fallback=allow_python_fallback)
        self.preparation: Preparation | None = None

    def start(self, resume, repos, job_description, build_results, mode):
        params = StartParams.model_validate({
            "resume": resume, "repos": repos, "job_description": job_description,
            "build_results": build_results, "mode": mode,
        })
        prepared = self.engine.prepare(params)
        self.preparation = prepared
        return prepared.brief.harness_dict()
