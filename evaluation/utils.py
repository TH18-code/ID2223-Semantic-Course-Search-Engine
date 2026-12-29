import math
import re
from schemas import UserQuery, InferenceResult, StudyPlan, Course
from statistics import mean, stdev

_PROJECT_KEEP_RE = re.compile(
    r"project management|management of projects|project-based|projektledning|map projection",
    re.IGNORECASE,
)
_PROJECT_TOKEN_RE = re.compile(r"\b(project|projekt|projects)\b", re.IGNORECASE)
_THESIS_NAME_RE = re.compile(
    r"degree project|degree projekt|examensarbete|\bthesis\b",
    re.IGNORECASE,
)
_PHD_LEVELS = {"phd", "third cycle"}
_ADVANCED_LEVELS = {"advanced", "second cycle"}


def _normalized(value: str | None) -> str:
    return (value or "").strip().lower()


def _plan_credits(plan: StudyPlan) -> float:
    return sum(course.credits for course in plan.courses)


def _plan_periods(plan: StudyPlan) -> set[int]:
    covered: set[int] = set()
    for course in plan.courses:
        covered.update(course.periods)
    return covered


def _is_thesis_course(course: Course) -> bool:
    if (course.code or "").strip().upper().endswith("X"):
        return True
    return bool(_THESIS_NAME_RE.search(course.name or ""))


def _is_project_course(course: Course) -> bool:
    name = course.name or ""
    if _PROJECT_KEEP_RE.search(name):
        return False
    return bool(_PROJECT_TOKEN_RE.search(name))


def _is_phd_course(course: Course) -> bool:
    return _normalized(course.course_level) in _PHD_LEVELS


def _is_advanced_course(course: Course) -> bool:
    return _normalized(course.course_level) in _ADVANCED_LEVELS


def calculate_cvr(
    user_query: UserQuery,
    inference_result: InferenceResult,
) -> float | None:
    """
    Constraint Violation Rate: ratio of violated user constraints across suggested study plans.
    Returns None when no plans were returned.
    """
    plans = inference_result.plans
    if not plans:
        return None

    con = user_query.constraints
    requested_periods = set(user_query.periods or [])
    num_of_constraints, constraints_violated = 0, 0

    if con is not None:
        # 1. Credit budget: exact match or maximum
        if con.max_total_credits is not None:
            budget = float(con.max_total_credits)
            if con.exact_credits:
                violated = any(
                    not math.isclose(_plan_credits(plan), budget, abs_tol=1e-6)
                    for plan in plans
                )
            else:
                violated = any(_plan_credits(plan) > budget for plan in plans)
            if violated:
                constraints_violated += 1
            num_of_constraints += 1

        # 2. Course language
        if con.course_language is not None:
            language = _normalized(con.course_language)
            allowed_languages = {"english", "swedish"} if language == "both" else {language}
            if any(
                _normalized(course.course_language) not in allowed_languages
                for plan in plans
                for course in plan.courses
            ):
                constraints_violated += 1
            num_of_constraints += 1

        # 3. Course level
        if con.course_level is not None:
            requested_level = _normalized(con.course_level)
            if any(
                _normalized(course.course_level) != requested_level
                for plan in plans
                for course in plan.courses
            ):
                constraints_violated += 1
            num_of_constraints += 1

        # 4. No exams (only evaluated when true)
        if con.no_exams:
            if any(not course.no_exams for plan in plans for course in plan.courses):
                constraints_violated += 1
            num_of_constraints += 1

        # 5. Project included (only evaluated when true)
        if con.project_included:
            if any(not course.project_included for plan in plans for course in plan.courses):
                constraints_violated += 1
            num_of_constraints += 1

        # 6. Cover all selected periods
        if con.require_all_periods and requested_periods:
            if any(_plan_periods(plan) != requested_periods for plan in plans):
                constraints_violated += 1
            num_of_constraints += 1

        # 7. Swedish-only search is limited to basic-level courses
        language = _normalized(con.course_language)
        requested_level = _normalized(con.course_level)
        if language == "swedish":
            if requested_level in _ADVANCED_LEVELS | {"both"} or any(
                _is_advanced_course(course) or _is_phd_course(course)
                for plan in plans
                for course in plan.courses
            ):
                constraints_violated += 1
            num_of_constraints += 1

    # 8. Exactly one requested study period
    if len(requested_periods) != 1:
        constraints_violated += 1
    num_of_constraints += 1

    # 9. Requested study periods
    if requested_periods:
        if any(
            (not course.periods) or (not set(course.periods).issubset(requested_periods))
            for plan in plans
            for course in plan.courses
        ):
            constraints_violated += 1
        num_of_constraints += 1

    # 10. Plans contain one or two courses
    if any(len(plan.courses) not in {1, 2} for plan in plans):
        constraints_violated += 1
    num_of_constraints += 1

    # 11. Exclude PhD, thesis, and dedicated project courses
    if any(
        _is_phd_course(course) or _is_thesis_course(course) or _is_project_course(course)
        for plan in plans
        for course in plan.courses
    ):
        constraints_violated += 1
    num_of_constraints += 1

    return (constraints_violated / num_of_constraints) if num_of_constraints > 0 else 0.0


def list_analysis(data_list: list[float]) -> dict[str, float | None]:
    """
    Calculates min, max, mean, and standard deviation for a list of numbers.
    Returns safe defaults (0.0 or None) if the list is empty.
    """
    cleaned_list = list(filter(lambda x: x is not None, data_list))
    
    if not cleaned_list:
        return {
            "min":      None,
            "max":      None,
            "mean":     0.0,
            "std":      0.0,
        }

    return {
        "min":      min(cleaned_list),
        "max":      max(cleaned_list),
        "mean":     mean(cleaned_list),
        "std":      stdev(cleaned_list) if len(cleaned_list) > 1 else 0.0,
    }


def _empty_score_summary() -> dict[str, float | None]:
    return {
        "min": None,
        "max": None,
        "mean": None,
    }


def summarize_plan_scores(scores: list[float]) -> dict[str, float | None]:
    """
    Min, max, and mean of the plan scores for a single evaluation entry.
    """
    if not scores:
        return _empty_score_summary()

    return {
        "min": min(scores),
        "max": max(scores),
        "mean": mean(scores),
    }


def score_analysis(plan_score_lists: list[list[float]]) -> dict[str, dict[str, float | None]]:
    """
    For each entry, compute min/max/mean of its plan scores, then take min/max/mean
    of those per-entry values across all fetched entries.

    Result keys:
      min  -> stats of per-entry minima   (min-min, min-max, min-mean)
      max  -> stats of per-entry maxima   (max-min, max-max, max-mean)
      mean -> stats of per-entry means    (mean-min, mean-max, mean-mean)
    """
    summaries = [summarize_plan_scores(scores) for scores in plan_score_lists]
    result: dict[str, dict[str, float | None]] = {}

    for key in ("min", "max", "mean"):
        values = [summary[key] for summary in summaries if summary[key] is not None]
        if not values:
            result[key] = _empty_score_summary()
        else:
            result[key] = {
                "min": min(values),
                "max": max(values),
                "mean": mean(values),
            }

    return result
