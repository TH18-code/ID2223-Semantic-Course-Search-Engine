from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal
import os

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from inference.search_backend import DEFAULT_DB_PATH, rank_plans

app = FastAPI(title="KTH Course Search & Plan Ranker API", version="0.1.0")

logger = logging.getLogger(__name__)
EVALUATION_URL = os.getenv(
    "EVALUATION_URL",
    "http://localhost:8000/automated_eval"
)

# 允許 Vite 前端 (localhost:5173) 呼叫
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_single_period(periods: list[int]) -> list[int]:
    if len(periods) != 1 or periods[0] not in {1, 2, 3, 4}:
        raise ValueError("Select exactly one study period (1, 2, 3, or 4).")
    return periods


def _english_required_for_level(course_level: str | None) -> bool:
    level = (course_level or "").strip().lower()
    return level in {"", "both", "advanced", "second cycle", "phd", "third cycle"}


def _validate_language_for_level(course_level: str | None, language: str | None) -> None:
    lang = (language or "").strip().lower()
    if lang == "swedish" and _english_required_for_level(course_level):
        raise ValueError(
            "Advanced-level courses at KTH are taught in English. "
            "Allow English or both languages when searching advanced or mixed levels."
        )


class Constraints(BaseModel):
    semester: str | None = "Spring 2027"
    language: str | None = "English"
    course_level: str | None = "Second cycle"
    periods: list[int] = Field(default_factory=lambda: [3])
    credit_budget: float | None = 15.0
    exact_credits: bool = True
    require_all_periods: bool = False
    school_prefix: str | None = None
    campus: str | None = None

    @field_validator("periods")
    @classmethod
    def periods_must_be_single(cls, value: list[int]) -> list[int]:
        return _validate_single_period(value)

    @model_validator(mode="after")
    def language_matches_level(self) -> "Constraints":
        _validate_language_for_level(self.course_level, self.language)
        return self


class RankPlansRequest(BaseModel):
    query: str = Field(..., min_length=1)
    constraints: Constraints = Field(default_factory=Constraints)
    method: Literal["keyword", "semantic"] = "semantic"
    top_k: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/rank-plans")
def rank_plans_endpoint(req: RankPlansRequest) -> dict:
    db_path = Path(DEFAULT_DB_PATH)
    if not db_path.exists():
        raise HTTPException(status_code=500, detail=f"Database not found: {db_path}")

    return rank_plans(
        query=req.query,
        constraints=req.constraints.model_dump(),
        method=req.method,
        db_path=str(db_path),
        top_k=req.top_k,
    )

_LEVEL_IN = {"advanced": "Second cycle", "basic": "First cycle", "phd": "Third cycle"}
_LEVEL_OUT = {"Second cycle": "advanced", "First cycle": "basic", "Third cycle": "phd"}


class InferenceConstraints(BaseModel):
    max_total_credits: float | None = 15.0
    course_level: str | None = None
    course_language: str | None = None
    no_exams: bool | None = None
    project_included: bool | None = None
    exact_credits: bool = True
    require_all_periods: bool = False

    @model_validator(mode="after")
    def language_matches_level(self) -> "InferenceConstraints":
        _validate_language_for_level(self.course_level, self.course_language)
        level = (self.course_level or "").strip().lower()
        if level in {"phd", "third cycle"}:
            raise ValueError("PhD courses are not included in study-plan search.")
        return self


class InferenceRequest(BaseModel):
    learning_goal: str = Field(..., min_length=1)
    periods: list[int] = Field(default_factory=lambda: [3])
    constraints: InferenceConstraints = Field(default_factory=InferenceConstraints)
    method: Literal["keyword", "semantic"] = "semantic"
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("periods")
    @classmethod
    def periods_must_be_single(cls, value: list[int]) -> list[int]:
        return _validate_single_period(value)


@app.post("/inference")
def inference_endpoint(req: InferenceRequest) -> dict:
    db_path = Path(DEFAULT_DB_PATH)
    if not db_path.exists():
        raise HTTPException(status_code=500, detail=f"Database not found: {db_path}")

    c = req.constraints
    level_raw = (c.course_level or "").strip().lower()
    mapped_level = (
        None if level_raw in {"", "both"}
        else _LEVEL_IN.get(level_raw, c.course_level)
    )

    internal_constraints = {
        "semester": None, # TH note: i removed this constraint
        "language": c.course_language,
        "course_level": mapped_level,
        "periods": req.periods,
        "credit_budget": c.max_total_credits,
        "exact_credits": c.exact_credits,
        "require_all_periods": c.require_all_periods,
        "no_exams": c.no_exams,
        "project_included": c.project_included,
    }

    res = rank_plans(
        query=req.learning_goal,
        constraints=internal_constraints,
        method=req.method,
        db_path=str(db_path),
        top_k=req.top_k,
    )

    plans_out = []
    for p in res["plans"]:
        courses_out = [
            {
                "code": co["code"],
                "name": co["name"],
                "credits": co["credits"],
                "periods": co["periods"],
                "course_level": _LEVEL_OUT.get(co["course_level"], co["course_level"]),
                "course_language": (co["language"] or "").lower(),
                "no_exams": co.get("no_exams"),
                "project_included": co.get("project_included"),
                "description": co.get("description") or "",
                "course_content": co.get("course_content") or "",
                "learning_outcomes": co.get("learning_outcomes") or "",
                "url": co["url"],
            }
            for co in p["courses"]
        ]
        names = " + ".join(co["name"] for co in courses_out)
        plans_out.append(
            {
                "rank": p["rank"],
                "title": names,
                "explanation": (
                    f"Combined semantic/keyword score: {p['plan_score']} "
                    f"({p['total_credits']} credits, periods {p['covered_periods']})."
                ),
                "courses": courses_out,
            }
        )

    inference_result = {"plans": plans_out}
    query_id = None
    if plans_out:
        evaluation_payload = {
            "user_query": {
                "learning_goal": req.learning_goal,
                "periods": req.periods,
                "constraints": {
                    "max_total_credits": c.max_total_credits,
                    "course_level": (
                        _LEVEL_OUT.get(mapped_level, mapped_level.lower())
                        if mapped_level else None
                    ),
                    "course_language": (c.course_language or "").strip().lower() or None,
                    "no_exams": c.no_exams,
                    "project_included": c.project_included,
                    "exact_credits": c.exact_credits,
                    "require_all_periods": c.require_all_periods,
                },
            },
            "plan_scores": [p['plan_score'] for p in res["plans"]],
            "inference_result": inference_result,
            "retrieval_method": req.method,
        }

        try:
            response = requests.post(
                EVALUATION_URL,
                json=evaluation_payload,
                timeout=(3, 30),
            )
            response.raise_for_status()
            query_id = response.json().get("id")
        except (requests.RequestException, ValueError, AttributeError) as exc:
            # Evaluation failure should not prevent returning the course plans.
            logger.warning("Automated evaluation failed: %s", exc)

    return {**inference_result, "query_id": query_id}
