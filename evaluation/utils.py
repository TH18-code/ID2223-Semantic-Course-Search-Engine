from schemas import UserQuery, InferenceResult
from statistics import mean, stdev


def calculate_cvr(
    user_query: UserQuery,
    inference_result: InferenceResult,
) -> float:
    """
    Constraint Violation Rate: ratio of violated user constraints across suggested study plans.
    """
    con = user_query.constraints
    plans = inference_result.plans

    if not con or not plans:
        return 0.0

    num_of_constraints, constraints_violated = 0, 0

    # 1. Max total credits per plan
    if con.max_total_credits is not None:
        if any(sum(c.credits for c in p.courses) > con.max_total_credits for p in plans):
            constraints_violated += 1
        num_of_constraints += 1

    # 2. Course language
    if con.course_language is not None:
        language = con.course_language.strip().lower()
        allowed_languages = {"english", "swedish"} if language == "both" else {language}
        if any(c.course_language.strip().lower() not in allowed_languages for p in plans for c in p.courses):
            constraints_violated += 1
        num_of_constraints += 1

    # 3. Course level
    if con.course_level is not None:
        if any(c.course_level != con.course_level for p in plans for c in p.courses):
            constraints_violated += 1
        num_of_constraints += 1

    # 4. No exams (fixed field name: no_exams)
    if con.no_exams:
        if any(not c.no_exams for p in plans for c in p.courses):
            constraints_violated += 1
        num_of_constraints += 1

    # 5. Project included
    if con.project_included:
        if any(not c.project_included for p in plans for c in p.courses):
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
