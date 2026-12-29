from pydantic import BaseModel
from typing import List, Optional, Literal


class UserQueryConstraints(BaseModel):
    max_total_credits: Optional[float] = None
    course_level: Optional[str] = None
    course_language: Optional[str] = None
    no_exams: Optional[bool] = None
    project_included: Optional[bool] = None
    exact_credits: Optional[bool] = None
    require_all_periods: Optional[bool] = None


class UserQuery(BaseModel):
    learning_goal: str
    periods: List[int]
    constraints: Optional[UserQueryConstraints] = None


class Course(BaseModel):
    code: str
    name: str
    credits: float
    periods: List[int]
    course_level: str
    course_language: str
    no_exams: Optional[bool]
    project_included: Optional[bool]
    description: Optional[str] = None
    course_content: Optional[str] = None
    learning_outcomes: Optional[str] = None
    url: str


class StudyPlan(BaseModel):
    rank: int
    title: str
    #explanation: str
    courses: List[Course]


class InferenceResult(BaseModel):
    plans: List[StudyPlan]


class UserFeedbackRequest(BaseModel):
    id: int
    user_feedback: Literal[-1.0, 0.0, 1.0, -1, 0, 1]


class EvaluationEntryRequest(BaseModel):
    user_query: UserQuery
    plan_scores: List[float]
    inference_result: InferenceResult
    retrieval_method: Literal["keyword", "semantic", "hybrid"]

class TopicRelevanceScore(BaseModel):
    score: Literal["0.0", "0.25", "0.5", "0.75", "1.0"]
