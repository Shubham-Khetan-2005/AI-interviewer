import json
from io import BytesIO
from urllib.request import Request

from pydantic import BaseModel, ConfigDict
import pytest

from interviewer.inference import InferenceError, LlamaServer
from interviewer.metrics import Measure


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int


class LocalTransport:
    response_json = '{"count":2}'
    finish_reason = "stop"

    def open(self, request, *, timeout):
        assert request.full_url == "http://127.0.0.1:8080/v1/chat/completions"
        assert timeout == 15
        self.request_json = json.loads(request.data)
        reply = {"choices": [{
            "finish_reason": self.finish_reason,
            "message": {"content": self.response_json},
        }]}
        reply["usage"] = {"prompt_tokens": 31, "completion_tokens": 7}
        return BytesIO(json.dumps(reply).encode())


@pytest.fixture
def client():
    client = LlamaServer()
    client.http = LocalTransport()
    return client


def test_repeatable_request_and_validated_output(client):
    requests = []
    for _ in range(3):
        assert client.generate("Count items", "['a', 'b']", Result).count == 2
        requests.append(client.http.request_json)
    assert requests[0] == requests[1] == requests[2]
    assert requests[0]["temperature"] == 0
    assert requests[0]["cache_prompt"] is False
    assert requests[0]["response_format"]["schema"]["additionalProperties"] is False


@pytest.mark.parametrize("reply,finish", [('{"count":"2"}', "stop"), ('{"count":2,"x":1}', "stop"),
                                           ("broken", "stop"), ('{"count":2}', "length")])
def test_invalid_reply_fails_closed(client, reply, finish):
    client.http.response_json = reply
    client.http.finish_reason = finish
    with pytest.raises(InferenceError):
        client.generate("Count", "data", Result)


def test_no_redirect():
    from interviewer.inference import RejectRedirects

    handler = RejectRedirects()
    reply = handler.http_error_302(
        Request("http://127.0.0.1:8080"), BytesIO(), 302, "redirect",
        {"location": "https://example.invalid"},
    )
    assert reply is None


def test_metrics():
    with Measure() as measurement:
        assert measurement.seconds == 0
    assert measurement.seconds > 0
    assert measurement.peak_rss_bytes > 0
    assert measurement.peak_vram_bytes is None


def test_actual_usage_fields_and_raw_json_are_exposed(client):
    result, usage = client.generate_measured("Count", "data", Result)
    assert result.count == 2
    assert (usage.input_tokens, usage.output_tokens) == (31, 7)
    assert usage.raw_json == '{"count":2}'


def test_benchmark_oracles_have_distinguishable_expected_outcomes():
    from bench.workloads import CASES

    cases = {case.name: case for case in CASES}
    assert len(cases) == len(CASES)
    assert cases["answer_injection"].expected == cases["wrong_http_code"].expected
    assert cases["unmeasured_performance"].expected.status == "unclear"
    assert cases["java_trace"].expected.value == 8


def test_evaluate_trial_distinguishes_equivalence_citations_and_format():
    from bench.feasibility import evaluate_trial, summarize_cases
    from bench.workloads import CASES, ClaimResult

    cases = {case.name: case for case in CASES}
    unmeasured = cases["unmeasured_performance"]
    equiv = evaluate_trial(unmeasured, ClaimResult(status="unclear", evidence=["db"]), {"db", "http"})
    assert equiv["format_valid"] is True
    assert equiv["factually_correct"] is True
    assert equiv["citation_ids_valid"] is True
    assert equiv["citation_accurate"] is True
    assert equiv["equivalent_correct"] is True
    assert equiv["correct"] is False

    hallucinated = evaluate_trial(
        cases["answer_injection"],
        ClaimResult(status="contradicted", evidence=["admin"]),
        {"db", "http"},
    )
    assert hallucinated["factually_correct"] is True
    assert hallucinated["citation_ids_valid"] is False
    assert hallucinated["citation_accurate"] is False
    assert hallucinated["equivalent_correct"] is False

    broken = evaluate_trial(unmeasured, None, {"db", "http"})
    assert broken["format_valid"] is False
    assert broken["factually_correct"] is False

    summary = summarize_cases(
        {"peak_rss_bytes": 1000, "peak_vram_bytes": 2000},
        [{
            "case": "answer_injection",
            "group": "interview_answer",
            "reproducible": True,
            "raw_reproducible": True,
            "trials": [{**hallucinated, "seconds": 1.2, "peak_rss_bytes": 1200, "peak_vram_bytes": 2500}],
        }],
    )
    assert summary["injection_resistant"] is True
    assert summary["citation_valid_count"] == 0
    assert summary["peak_vram_bytes"] == 2500
