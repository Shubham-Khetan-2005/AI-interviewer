"""Deterministic evidence-based candidate ranking for the official rank() contract."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RankedCandidate:
    candidate: str
    verdict: str
    ownership: float
    understanding: float
    design_reasoning: float
    job_fit_mean: float
    job_fit_min: float
    tech_score: float
    point_score: float
    low: float
    high: float
    assessed_skills: int
    total_skills: int
    assessed_job_fit: int
    total_job_fit: int


def _norm_level(level: int | None) -> float:
    if level is None:
        return 0.0
    return max(0.0, min(1.0, float(level) / 4.0))


def score_candidate(candidate_id: str, report: dict) -> RankedCandidate:
    skills = report.get("skills") or {}
    skill_levels = [(skills.get(k) or {}).get("level") for k in ("ownership", "understanding", "design_reasoning")]
    assessed_skills = sum(1 for lvl in skill_levels if lvl is not None)
    ownership = _norm_level(skill_levels[0])
    understanding = _norm_level(skill_levels[1])
    design_reasoning = _norm_level(skill_levels[2])

    job_fit_entries = report.get("job_fit") or []
    jf_levels = [entry.get("level") for entry in job_fit_entries]
    assessed_job_fit = sum(1 for lvl in jf_levels if lvl is not None)
    jf_scores = [_norm_level(lvl) for lvl in jf_levels]
    job_fit_mean = sum(jf_scores) / len(jf_scores) if jf_scores else 0.0
    job_fit_min = min(jf_scores) if jf_scores else 0.0

    # Weight verified ownership and job fit highest per the hackathon rubric.
    # Unassessed skills contribute 0 to point_score (never rewarding missing evidence),
    # while missing-evidence potential is reflected in the uncertainty upper bound `high`.
    tech_score = (
        0.35 * ownership
        + 0.35 * job_fit_mean
        + 0.10 * job_fit_min
        + 0.12 * understanding
        + 0.08 * design_reasoning
    )
    potential_jf_mean = (
        sum(lvl / 4.0 if lvl is not None else 0.75 for lvl in jf_levels) / len(jf_levels)
        if jf_levels else 0.0
    )
    potential_tech = (
        0.35 * (ownership if skill_levels[0] is not None else 0.75)
        + 0.35 * potential_jf_mean
        + 0.10 * (job_fit_min if assessed_job_fit == len(jf_levels) and jf_levels else 0.50)
        + 0.12 * (understanding if skill_levels[1] is not None else 0.75)
        + 0.08 * (design_reasoning if skill_levels[2] is not None else 0.75)
    )
    verdict = report.get("verdict", "Inconclusive")
    if verdict == "Author":
        point = tech_score
        low, high = tech_score, max(tech_score, potential_tech)
    elif verdict == "Not Author":
        point = 0.15 * tech_score
        low, high = point, point
    else:
        # Inconclusive is discounted rather than treated as Not Author, with explicit uncertainty band.
        point = 0.75 * tech_score
        low, high = 0.20 * tech_score, max(tech_score, potential_tech)

    return RankedCandidate(
        candidate=candidate_id,
        verdict=verdict,
        ownership=round(ownership, 4),
        understanding=round(understanding, 4),
        design_reasoning=round(design_reasoning, 4),
        job_fit_mean=round(job_fit_mean, 4),
        job_fit_min=round(job_fit_min, 4),
        tech_score=round(tech_score, 4),
        point_score=round(point, 4),
        low=round(low, 4),
        high=round(high, 4),
        assessed_skills=assessed_skills,
        total_skills=3,
        assessed_job_fit=assessed_job_fit,
        total_job_fit=len(jf_levels),
    )


def rank_candidates(reports: list[dict]) -> dict:
    scored = [score_candidate(entry["candidate"], entry["report"]) for entry in reports]
    verdict_priority = {"Author": 0, "Inconclusive": 1, "Not Author": 2}
    ordered = sorted(
        scored,
        key=lambda c: (-c.point_score, verdict_priority.get(c.verdict, 1), -c.job_fit_mean, -c.ownership, c.candidate),
    )

    ranking: list[dict[str, str]] = []
    for idx, item in enumerate(ordered):
        overlaps: list[str] = []
        for neighbor_idx in (idx - 1, idx + 1):
            if 0 <= neighbor_idx < len(ordered):
                other = ordered[neighbor_idx]
                if (item.verdict == "Inconclusive" or other.verdict == "Inconclusive") and max(item.low, other.low) <= min(item.high, other.high):
                    overlaps.append(other.candidate)
        reason = (
            f"Verdict={item.verdict}, composite={item.point_score:.3f} "
            f"(ownership={item.ownership:.2f}, job_fit={item.job_fit_mean:.2f}, "
            f"understanding={item.understanding:.2f}, design={item.design_reasoning:.2f})."
        )
        missing_skills = item.total_skills - item.assessed_skills
        missing_jf = item.total_job_fit - item.assessed_job_fit
        if item.tech_score == 0.0:
            reason += f" Insufficient verified evidence (0/{item.total_skills} skills, 0/{item.total_job_fit} JD reqs assessed)."
        elif missing_skills > 0 or missing_jf > 0:
            reason += f" Unassessed dimensions: {missing_skills}/{item.total_skills} skills, {missing_jf}/{item.total_job_fit} JD reqs."
        if item.verdict == "Inconclusive":
            reason += f" Inconclusive band [{item.low:.3f}, {item.high:.3f}]"
            if overlaps:
                reason += f" overlaps {', '.join(overlaps)}."
            else:
                reason += "."
        elif overlaps:
            reason += f" Adjacent uncertainty overlap with {', '.join(overlaps)}."
        ranking.append({"candidate": item.candidate, "reason": " ".join(reason.split())})

    return {"ranking": ranking}
