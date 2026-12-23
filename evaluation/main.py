from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, Float, DateTime, Text, JSON, text
from sqlalchemy.orm import sessionmaker, Session, declarative_base
from sqlalchemy.sql import func
from sqlalchemy.exc import SQLAlchemyError
import os
from utils import calculate_cvr, list_analysis
from google import genai
from google.genai import types
import json
from google.genai.errors import APIError
from schemas import (
    UserQuery,
    InferenceResult,
    UserFeedbackRequest,
    EvaluationEntryRequest,
    TopicRelevanceScore
)
from pydantic import BaseModel
from typing import Literal


# Setup
load_dotenv()
app = FastAPI()

# Add CORS middleware to allow requests from your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:8001", "http://localhost:81"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Google Gemini setup
gemini_api_key = os.getenv("GEMINI_API_KEY")
gemini_enabled = True
if not gemini_api_key:
    print(f"Gemini not accessible. Excluding LLM features")
    gemini_enabled = False
else:
    gemini_client = genai.Client(api_key=gemini_api_key)


# Create tables required
class Evaluation(Base):
    __tablename__ = "evaluations"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    cvr = Column(Float)
    llm_relevance_score = Column(Float)
    user_feedback = Column(Float)  # +1 = good, -1 = bad
    retrieval_method = Column(Text)

    # Full payloads
    user_query = Column(JSON)
    inference_result = Column(JSON)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


RUBRIC_SYSTEM_INSTRUCTION = """
Evaluate how relevantly the recommended study plans address the user's learning_goal.
Assign a score strictly according to this rubric:
- 0.0: Recommended courses and plan titles have no connection to the user's learning_goal.
- 0.25: Only tangentially related to the learning_goal, or covers only a minor aspect while ignoring the main subjects requested.
- 0.5: Covers one part of a multi-part learning_goal (e.g., machine learning only) while completely omitting another core part (e.g., robotics), or explanations do not match the courses.
- 0.75: All plans address the core topics in learning_goal, though lower-ranked plans are less balanced or explanations are slightly generic.
- 1.0: Every plan directly and accurately addresses all aspects of learning_goal, explanations clearly justify the course selection, and Rank 1 is the strongest overall match.
""".strip()


@app.get("/status")
def status(db: Session = Depends(get_db)):
    """
    Used for checking status of API.
    """
    db_accessible = False
    try:
        db.execute(text("SELECT 1"))
        db_accessible = True
    except SQLAlchemyError as e:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {str(e)}"
        )
    return {
        "evaluation_api": True,
        "database_status": db_accessible,
        "gemini_status": gemini_enabled
    }


@app.post("/user_feedback")
def user_feedback(payload: UserFeedbackRequest, db: Session = Depends(get_db)):
    """
    Adds user feedback to an existing database entry via JSON body.
    """
    try:
        existing_entry = db.query(Evaluation).filter(Evaluation.id == payload.id).first()

        if not existing_entry:
            raise HTTPException(
                status_code=404,
                detail=f"Evaluation entry with id {payload.id} not found"
            )

        existing_entry.user_feedback = float(payload.user_feedback)
        db.commit()
        db.refresh(existing_entry)

        return {
            "status":  "success",
            "message": "Feedback received"
        }

    except HTTPException:
        raise
    except SQLAlchemyError as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.post("/automated_eval")
def automated_eval(payload: EvaluationEntryRequest, db: Session = Depends(get_db)):
    """
    Saves the user's query, results, and retrieval method in the database via JSON body,
    also perform automatic evaluation, including Constraint Violation Rate, and
    LLM based relevance score.

    NOTE: This task could be done using a separate worker, but as the project is very
    basic and is not expected to be deployed for the public, simply triggering this
    evaluation here should be fine.
    """
    try:

        # LLM Based Relevance Score
        eval_input = json.dumps(
            {
                "learning_goal": payload.user_query.learning_goal,
                "plans": [
                    {
                        "rank": p.rank,
                        "title": p.title,
                        "explanation": p.explanation,
                        "courses": [{"code": c.code, "name": c.name} for c in p.courses],
                    }
                    for p in payload.inference_result.plans
                ],
            },
            indent=2,
        )

        if gemini_enabled:
            try:
                response = gemini_client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=eval_input,
                    config=types.GenerateContentConfig(
                        system_instruction=RUBRIC_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=TopicRelevanceScore,
                        temperature=0.0,
                    ),
                )
                relevance_score = float(response.parsed.score)
            except APIError as e:
                raise HTTPException(status_code=502, detail=f"Gemini evaluation failed: {str(e)}")

        cvr = calculate_cvr(payload.user_query, payload.inference_result)

        db_eval = Evaluation(
            cvr = cvr,
            llm_relevance_score = relevance_score,
            retrieval_method = payload.retrieval_method,
            user_query = payload.user_query.model_dump(),
            inference_result = payload.inference_result.model_dump(),
        )
        db.add(db_eval)
        db.commit()
        db.refresh(db_eval)

        return {
            "status":               "success",
            "id":                   db_eval.id,
            "cvr":                  cvr,
            "llm_relevance_score":  relevance_score,
            "retrieval_method":     payload.retrieval_method, 
        }

    except SQLAlchemyError as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=f"Failed inserting data for evaluation: {str(e)}")


@app.get("/evaluation_entries")
def get_eval_entries(amount: int = 10, retrieval_method: str = "any", db: Session = Depends(get_db)):
    """
    Get the last X evaluation entry from the database
    """
    if retrieval_method not in ["any", "keyword", "semantic", "hybrid"]:
        raise HTTPException(
            status_code=400,
            detail=f'Invalid retrieval_method {retrieval_method}. Allowed formats: "any", "keyword", "semantic", "hybrid"'
        )
    
    try:
        if retrieval_method == "any":
            entries = (
                db.query(Evaluation)
                    .order_by(Evaluation.created_at.desc())
                    .limit(amount)
            ).all()
        else:
            entries = (
                db.query(Evaluation)
                    .filter_by(retrieval_method = retrieval_method)
                    .order_by(Evaluation.created_at.desc())
                    .limit(amount)
            ).all()

        result = []
        cvr_lst = []
        llm_relevance_score_lst = []
        user_feedback_lst = []

        for entry in entries:
            result.append({
                "id":                   entry.id,
                "created_at":           entry.created_at,
                "retrieval_method":     entry.retrieval_method,
                "cvr":                  entry.cvr,
                "llm_relevance_score":  entry.llm_relevance_score,
                "user_feedback":        entry.user_feedback,
            })
            cvr_lst.append(entry.cvr)
            llm_relevance_score_lst.append(entry.llm_relevance_score)
            user_feedback_lst.append(entry.user_feedback)

        return {
            "status":   "success",
            "data":     result,
            "count":    len(result),

            "cvr":                  list_analysis(cvr_lst),
            "llm_relevance_score":  list_analysis(llm_relevance_score_lst),
            "user_feedback":        list_analysis(user_feedback_lst),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch CVR entries: {str(e)}")