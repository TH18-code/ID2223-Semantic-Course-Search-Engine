from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, Float, DateTime, text
from sqlalchemy.orm import sessionmaker, Session, declarative_base
from sqlalchemy.sql import func
from sqlalchemy.exc import SQLAlchemyError
import os
import random


# Setup
app = FastAPI()
load_dotenv()

# Database setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Create tables required
class Evaluation(Base):
    __tablename__ = "evaluations"
    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    cvr = Column(Float)  # Changed from Numeric to Float for SQLite compatibility
Base.metadata.create_all(bind=engine)

# Google Gemini setup
""" GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is required")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-pro') """


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Pydantic schemas for request validation
class Constraints(BaseModel):
    max_total_credits: Optional[float]  = None
    course_language: Optional[str]      = None
    course_level: Optional[str]         = None
    no_exam: Optional[bool]             = False
    project_included: Optional[bool]    = False


class QueryPayload(BaseModel):
    constraints: Constraints


class Course(BaseModel):
    credits: float
    course_language: Optional[str]      = None
    course_level: Optional[str]         = None
    no_exams: Optional[bool]            = False
    project_included: Optional[bool]    = False


class Plan(BaseModel):
    courses: List[Course]


class ResultPayload(BaseModel):
    plans: List[Plan]


class CVRRequest(BaseModel):
    query: QueryPayload
    result: ResultPayload


@app.get("/")
def read_root(db: Session = Depends(get_db)):
    """
    Used for checking status of API.
    """
    try:
        db.execute(text("SELECT 1"))
        db_status = "Accessible"
    except SQLAlchemyError as e:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {str(e)}"
        )
    return {"Database status": db_status}


@app.get("/constraint_violation_rate")
def get_cvr(db: Session = Depends(get_db)):
    """
    Get the last 10 constraint violation rate entries from the database
    """
    try:
        entries = db.query(Evaluation).order_by(Evaluation.created_at.desc()).limit(10).all()

        result = []
        for entry in entries:
            result.append({
                "id":           entry.id,
                "created_at":   entry.created_at,
                "cvr":          float(entry.cvr) if entry.cvr is not None else None
            })

        return {
            "status":   "success",
            "data":     result,
            "count":    len(result)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch CVR entries: {str(e)}")


@app.post("/constraint_violation_rate/rnd_populate")
def cvr_rnd_populate(amount: int, db: Session = Depends(get_db)):
    if amount is None or amount <= 0 or amount > 1000:
        raise HTTPException(
            status_code=400,
            detail="Amount must be provided, greater than 0, and less than or equal to 1000"
        )

    try:
        added_scores = []
        evaluations = []
        for _ in range(amount):
            score = round(random.random(), 2)
            added_scores.append(score)
            evaluations.append(Evaluation(cvr=score))

        db.add_all(evaluations)
        db.commit()
        return {
            "status":   "success",
            "data":     added_scores,
            "count":    amount
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/constraint_violation_rate")
def cvr(payload: CVRRequest, db: Session = Depends(get_db)):
    """
    Constraint Violation Rate, is used for measuring a ratio of how many constraint was violated
    during inference of the users query. It relies on query and results, which is compares using
    logic and numerical checks. The constraints are defined in the README.md file.
    """
    query = payload.query
    result = payload.result

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Missing data: query."
        )

    if not result:
        raise HTTPException(
            status_code=400,
            detail="Missing data: result."
        )

    num_of_constraints, constraints_violated = 0, 0
    con = query.constraints
    plans = result.plans

    """
    A single suggested plan with more than max total credits allowed means a non fulfilled
    constraint. Meaning if 3 plans are suggsted, 1 suggesting more than allowed, the whole
    query is deemed to have lower constaint score.
    """
    if con.max_total_credits is not None:
        fulfilled = True
        for p in plans:
            total_credits = sum(c.credits for c in p.courses)
            if total_credits > con.max_total_credits:
                fulfilled = False
                break
        if not fulfilled:
            constraints_violated += 1
        num_of_constraints += 1

    """
    Course language constraint (all must be fulfilled).
    """
    if con.course_language is not None:
        fulfilled = True
        for p in plans:
            for c in p.courses:
                if c.course_language != con.course_language:
                    fulfilled = False
                    break
            if not fulfilled:
                break
        if not fulfilled:
            constraints_violated += 1
        num_of_constraints += 1

    """
    Course level constraint (all must be fulfilled).
    """
    if con.course_level is not None:
        fulfilled = True
        for p in plans:
            for c in p.courses:
                if c.course_level != con.course_level:
                    fulfilled = False
                    break
            if not fulfilled:
                break
        if not fulfilled:
            constraints_violated += 1
        num_of_constraints += 1

    """
    No exam constraint (all must be fulfilled). Only check if no exam is a constraint, otherwise
    exam does not matter.
    """
    if con.no_exam:
        fulfilled = True
        for p in plans:
            for c in p.courses:
                if not c.no_exams:  # Violation occurs if a course does NOT have no_exams=True
                    fulfilled = False
                    break
            if not fulfilled:
                break
        if not fulfilled:
            constraints_violated += 1
        num_of_constraints += 1

    """
    Project included constraint (all must be fulfilled). Only check if project is a constraint,
    otherwise it does not matter.
    """
    if con.project_included:
        fulfilled = True
        for p in plans:
            for c in p.courses:
                if not c.project_included:
                    fulfilled = False
                    break
            if not fulfilled:
                break
        if not fulfilled:
            constraints_violated += 1
        num_of_constraints += 1

    """
    Calculate the constraint violation rate and store in the evaluation database.
    """
    violation_rate = (constraints_violated / num_of_constraints) if num_of_constraints > 0 else 0.0

    try:
        eval_entry = Evaluation(cvr=violation_rate)
        db.add(eval_entry)
        db.commit()
        db.refresh(eval_entry)
        return eval_entry
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(e))