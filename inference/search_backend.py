from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SearchMethod = Literal["keyword", "semantic"]
DEFAULT_DB_PATH = os.getenv("DATABASE_PATH", "course_data/databases/course_database")
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "course_data/databases/course_vector_database")

# Choose "gemini" for the precomputed Chroma embeddings or "minilm" for the local baseline.
SEMANTIC_BACKEND: Literal["gemini", "minilm"] = "minilm"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_EMBEDDING_DIMENSION = 748

# Drop plans whose combined retrieval score is below these method-specific floors.
MIN_PLAN_SCORE: dict[SearchMethod, float] = {
    "semantic": 0.35,
    "keyword": 0.12,
}

_PROJECT_KEEP_RE = re.compile(
    r"project management|management of projects|project-based|projektledning|map projection",
    re.IGNORECASE,
)
_PROJECT_TOKEN_RE = re.compile(r"\b(project|projekt|projects)\b", re.IGNORECASE)
_THESIS_NAME_RE = re.compile(
    r"degree project|degree projekt|examensarbete|\bthesis\b",
    re.IGNORECASE,
)


def _parse_periods(raw: Any) -> list[int]:
    if not raw:
        return []
    if isinstance(raw, list):
        return sorted({int(p) for p in raw})
    try:
        parsed = json.loads(raw)
        return sorted({int(p) for p in parsed})
    except (ValueError, TypeError):
        return []


def _build_course_text(row: dict[str, Any]) -> str:
    """組合 Courses 表的檢索文字欄位；權重靠重複 name 稍微拉高標題重要性。"""
    parts = [
        row.get("name") or "",
        row.get("name") or "",
        row.get("code") or "",
        row.get("main_subject") or "",
        row.get("department") or "",
        row.get("description") or "",
        row.get("course_content") or "",
        row.get("learning_outcomes") or "",
    ]
    return "\n".join(p.strip() for p in parts if p and p.strip())


def _safe_school_match(department: str | None, school_prefix: str | None) -> bool:
    if not school_prefix:
        return True
    dept = (department or "").strip()
    return dept == school_prefix or dept.startswith(f"{school_prefix}/")


def is_thesis_course(code: str | None, name: str | None) -> bool:
    """KTH degree-project codes end with X; names also mark thesis courses."""
    if (code or "").strip().upper().endswith("X"):
        return True
    return bool(_THESIS_NAME_RE.search(name or ""))


def is_project_course(name: str | None) -> bool:
    """True for dedicated project courses, excluding project-management subjects."""
    text = name or ""
    if _PROJECT_KEEP_RE.search(text):
        return False
    return bool(_PROJECT_TOKEN_RE.search(text))


def is_excluded_course(course: dict[str, Any]) -> bool:
    level = (course.get("course_level") or "").strip().lower()
    if level == "third cycle":
        return True
    if is_thesis_course(course.get("code"), course.get("name")):
        return True
    return is_project_course(course.get("name"))


class CourseSearchEngine:
    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        cache_dir: str | Path = "inference/search_cache",
        embedding_model: str = "all-MiniLM-L6-v2",
        school_prefix: str | None = None,
        enable_semantic: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.semantic_backend = SEMANTIC_BACKEND
        self.embedding_model_name = GEMINI_EMBEDDING_MODEL if self.semantic_backend == "gemini" else embedding_model
        self.school_prefix = school_prefix
        self.scope_tag = f"school_{school_prefix}" if school_prefix else "all_kth"

        # 載入資料
        self.courses: list[dict[str, Any]] = []
        self.code_to_idx: dict[str, int] = {}
        self.offerings: list[dict[str, Any]] = []
        self.corpus_texts: list[str] = []
        self._load_database()

        # 建立 TF-IDF 索引
        t0 = time.perf_counter()
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=50000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus_texts)
        self.tfidf_build_sec = time.perf_counter() - t0

        # 建立或讀取 SentenceTransformers 快取
        self.encoder = None
        self.embeddings: np.ndarray | None = None
        self.course_info_collection = None
        self.chroma_runtime_directory = None
        self.semantic_build_sec = 0.0
        self.semantic_cache_hit = False
        if enable_semantic:
            self._init_semantic_index()

    def _load_database(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            course_rows = conn.execute(
                """
                SELECT
                    code, name, url, credits, course_level, department,
                    main_subject, grade_scale, is_pass_fail,
                    is_discontinued, is_being_discontinued,
                    description, course_content, learning_outcomes,
                    eligibility, prerequisites, recommended_prerequisites,
                    has_exam, has_exam_confidence, has_project, has_project_confidence
                FROM Courses
                ORDER BY code
                """
            ).fetchall()

            for r in course_rows:
                d = dict(r)
                if not _safe_school_match(d.get("department"), self.school_prefix):
                    continue
                d["no_exams"] = None if d["has_exam"] is None else not bool(d["has_exam"])
                d["project_included"] = None if d["has_project"] is None else bool(d["has_project"])
                self.code_to_idx[d["code"]] = len(self.courses)
                self.courses.append(d)
                self.corpus_texts.append(_build_course_text(d))

            offering_rows = conn.execute(
                """
                SELECT
                    o.id AS offering_id, o.code, o.semester, o.application_code,
                    o.start_date, o.end_date, o.periods, o.period_details,
                    o.course_language, o.campus, o.study_pace_percent,
                    o.target_group, o.programmes, o.is_cancelled, o.schedule_url
                FROM Offerings AS o
                """
            ).fetchall()

            for r in offering_rows:
                d = dict(r)
                if d["code"] not in self.code_to_idx:
                    continue
                d["periods"] = _parse_periods(d.get("periods"))
                self.offerings.append(d)
        finally:
            conn.close()

    def _compute_corpus_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.embedding_model_name.encode("utf-8"))
        for c, text in zip(self.courses, self.corpus_texts):
            h.update(c["code"].encode("utf-8"))
            h.update(b"\0")
            h.update(text.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    def _init_semantic_index(self) -> None:
        if self.semantic_backend == "gemini":
            self._init_chroma_index()
            return

        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        self.encoder = SentenceTransformer(self.embedding_model_name)

        corpus_hash = self._compute_corpus_hash()
        emb_path = self.cache_dir / f"{self.scope_tag}_embeddings.npy"
        meta_path = self.cache_dir / f"{self.scope_tag}_meta.json"

        if emb_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("model_name") == self.embedding_model_name
                and meta.get("corpus_hash") == corpus_hash
                and meta.get("num_courses") == len(self.courses)
            ):
                self.embeddings = np.load(emb_path)
                self.semantic_cache_hit = True
                self.semantic_build_sec = time.perf_counter() - t0
                return

        vectors = self.encoder.encode(
            self.corpus_texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        np.save(emb_path, vectors)
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.embedding_model_name,
                    "corpus_hash": corpus_hash,
                    "num_courses": len(self.courses),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.embeddings = vectors
        self.semantic_build_sec = time.perf_counter() - t0

    def _init_chroma_index(self) -> None:
        import chromadb
        from chromadb.utils.embedding_functions import GoogleGeminiEmbeddingFunction

        t0 = time.perf_counter()
        if not (Path(VECTOR_DB_PATH) / "chroma.sqlite3").is_file():
            raise FileNotFoundError(f"Chroma database not found: {VECTOR_DB_PATH}")

        # Chroma updates its SQLite file when opened. Use a writable copy of the
        # checked-in database so inference does not change the original LFS files.
        self.chroma_runtime_directory = tempfile.TemporaryDirectory(prefix="course-chroma-")
        runtime_path = Path(self.chroma_runtime_directory.name) / "database"
        shutil.copytree(VECTOR_DB_PATH, runtime_path)
        chroma_client = chromadb.PersistentClient(path=str(runtime_path))
        self.course_info_collection = chroma_client.get_collection(
            name="course_info_collection",
            embedding_function=None,
        )
        # Course documents were embedded with RETRIEVAL_DOCUMENT; queries use RETRIEVAL_QUERY.
        self.encoder = GoogleGeminiEmbeddingFunction(
            model_name=GEMINI_EMBEDDING_MODEL,
            task_type="RETRIEVAL_QUERY",
            dimension=GEMINI_EMBEDDING_DIMENSION,
        )
        self.semantic_cache_hit = True
        self.semantic_build_sec = time.perf_counter() - t0

    def filter_offerings(self, constraints: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """硬性條件過濾，keyword 與 semantic 共用同一份候選清單。"""
        semester = constraints.get("semester")
        language = (constraints.get("language") or "").strip().lower()
        allowed_languages = {"english", "swedish"} if language == "both" else {language} if language else set()
        course_level = constraints.get("course_level")
        allowed_periods = set(constraints.get("periods") or [])
        school_prefix = constraints.get("school_prefix")
        campus = constraints.get("campus")
        max_single_credits = constraints.get("credit_budget")
        no_exams_req = constraints.get("no_exams")
        project_req = constraints.get("project_included")

        candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for off in self.offerings:
            if off.get("is_cancelled"):
                continue
            if semester and (off.get("semester") or "").strip().lower() != semester.strip().lower():
                continue
            if allowed_languages and (off.get("course_language") or "").strip().lower() not in allowed_languages:
                continue
            if campus and (off.get("campus") or "").strip().lower() != campus.strip().lower():
                continue

            periods = off["periods"]
            if allowed_periods and (not periods or not set(periods).issubset(allowed_periods)):
                continue

            course = self.courses[self.code_to_idx[off["code"]]]
            if course.get("is_discontinued"):
                continue
            if is_excluded_course(course):
                continue
            if course_level and (course.get("course_level") or "").strip().lower() != course_level.strip().lower():
                continue
            if school_prefix and not _safe_school_match(course.get("department"), school_prefix):
                continue

            credits = course.get("credits")
            if credits is None or credits <= 0:
                continue
            # Allow a course whose credits equal the budget so a single 7.5 hp course can be returned.
            if max_single_credits is not None and credits > float(max_single_credits) + 1e-6:
                continue
            if no_exams_req is True and course.get("no_exams") is not True:
                continue
            if project_req is True and course.get("project_included") is not True:
                continue

            candidates.append((course, off))
        return candidates

    def score_courses(self, query: str, course_indices: list[int], method: SearchMethod) -> np.ndarray:
        if not course_indices:
            return np.array([], dtype=np.float32)

        idx_arr = np.asarray(course_indices, dtype=np.int64)
        if method == "keyword":
            q_vec = self.vectorizer.transform([query])
            # TfidfVectorizer 預設 L2 normalize，內積即 cosine similarity
            scores = (self.tfidf_matrix[idx_arr] @ q_vec.T).toarray().ravel()
            return scores.astype(np.float32)

        if method == "semantic":
            if self.semantic_backend == "gemini":
                return self._score_chroma_courses(query, course_indices)

            if self.encoder is None or self.embeddings is None:
                raise RuntimeError("Semantic index is not initialized (enable_semantic=True required).")
            q_emb = self.encoder.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)[0]
            return (self.embeddings[idx_arr] @ q_emb).astype(np.float32)

        raise ValueError(f"Unknown method: {method}")

    def _score_chroma_courses(self, query: str, course_indices: list[int]) -> np.ndarray:
        if self.encoder is None or self.course_info_collection is None:
            raise RuntimeError("Chroma semantic index is not initialized.")

        course_codes = [self.courses[i]["code"] for i in course_indices]
        unique_codes = list(dict.fromkeys(course_codes))
        query_embedding = self.encoder([query])[0]
        results = self.course_info_collection.query(
            query_embeddings=[query_embedding],
            ids=unique_codes,
            n_results=len(unique_codes),
            include=["distances"],
        )
        # Chroma's stored cosine distance is 1 - cosine similarity.
        # Restore the original candidate order for the existing plan ranker.
        scores_by_code = {
            code: 1.0 - distance
            for code, distance in zip(results["ids"][0], results["distances"][0])
        }
        missing_codes = set(course_codes) - scores_by_code.keys()
        if missing_codes:
            raise RuntimeError(f"Missing Chroma embeddings for {len(missing_codes)} candidate courses.")
        return np.asarray([scores_by_code[code] for code in course_codes], dtype=np.float32)

    def rank_plans(
        self,
        query: str,
        constraints: dict[str, Any],
        method: SearchMethod = "semantic",
        top_k: int = 10,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        candidates = self.filter_offerings(constraints)
        if not candidates:
            return {
                "method": method,
                "query": query,
                "constraints": constraints,
                "num_candidate_offerings": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "plans": [],
            }

        # 去重計算每門課的分數，避免同一課程多個 offering 重複算
        unique_indices = sorted({self.code_to_idx[c["code"]] for c, _ in candidates})
        raw_scores = self.score_courses(query, unique_indices, method)
        score_by_idx = dict(zip(unique_indices, raw_scores.tolist()))

        # 依 (credits, periods) 分桶，只保留桶內前 top_k + 5 名不重複課程以保證 exact top-K
        buckets: dict[tuple[float, tuple[int, ...]], dict[str, tuple[float, dict[str, Any], dict[str, Any]]]] = {}
        for course, off in candidates:
            cr = round(float(course["credits"]), 2)
            p_key = tuple(off["periods"])
            b_key = (cr, p_key)
            sc = score_by_idx[self.code_to_idx[course["code"]]]
            bucket = buckets.setdefault(b_key, {})
            code = course["code"]
            if code not in bucket or sc > bucket[code][0]:
                bucket[code] = (sc, course, off)

        bucket_keys = sorted(buckets.keys())
        per_bucket_cap = top_k + 5
        trimmed: list[list[tuple[float, dict[str, Any], dict[str, Any]]]] = []
        for k in bucket_keys:
            items = sorted(buckets[k].values(), key=lambda x: (-x[0], x[1]["code"]))[:per_bucket_cap]
            trimmed.append(items)

        credit_budget = constraints.get("credit_budget")
        exact_credits = bool(constraints.get("exact_credits", True))
        allowed_periods = set(constraints.get("periods") or [])
        require_all_periods = bool(constraints.get("require_all_periods", False))
        min_plan_score = MIN_PLAN_SCORE[method]

        def _fits_budget(total_cr: float) -> bool:
            if credit_budget is None:
                return True
            budget = float(credit_budget)
            if exact_credits:
                return math.isclose(total_cr, budget, abs_tol=1e-6)
            return total_cr <= budget + 1e-6

        def _covers_required_periods(periods: set[int]) -> bool:
            if require_all_periods and allowed_periods:
                return periods == allowed_periods
            return True

        def _fmt(c: dict[str, Any], o: dict[str, Any], sc: float) -> dict[str, Any]:
            return {
                "code": c["code"],
                "name": c["name"],
                "no_exams": c.get("no_exams"),
                "project_included": c.get("project_included"),
                "credits": c["credits"],
                "department": c["department"],
                "course_level": c["course_level"],
                "language": o["course_language"],
                "semester": o["semester"],
                "periods": o["periods"],
                "period_details": o["period_details"],
                "campus": o["campus"],
                "prerequisites": c.get("prerequisites") or "",
                "recommended_prerequisites": c.get("recommended_prerequisites") or "",
                "eligibility": c.get("eligibility") or "",
                "is_being_discontinued": bool(c.get("is_being_discontinued")),
                "url": c["url"],
                "schedule_url": o.get("schedule_url") or "",
                "description": c.get("description") or "",
                "course_content": c.get("course_content") or "",
                "learning_outcomes": c.get("learning_outcomes") or "",
                "score": round(float(sc), 4),
            }

        # Each raw plan is (score, formatted courses, total credits, covered periods, sort codes).
        raw_plans: list[tuple[float, list[dict[str, Any]], float, list[int], tuple[str, ...]]] = []

        # Single-course plans: keep every unique course in a matching credit bucket.
        for i, (cr1, p1) in enumerate(bucket_keys):
            if not _fits_budget(cr1) or not _covers_required_periods(set(p1)):
                continue
            items = sorted(buckets[bucket_keys[i]].values(), key=lambda x: (-x[0], x[1]["code"]))
            for s1, c1, o1 in items:
                if s1 < min_plan_score:
                    continue
                raw_plans.append(
                    (
                        float(s1),
                        [_fmt(c1, o1, s1)],
                        round(float(c1["credits"]), 2),
                        sorted(set(o1["periods"])),
                        (c1["code"],),
                    )
                )

        for i in range(len(bucket_keys)):
            cr1, p1 = bucket_keys[i]
            items1 = trimmed[i]
            for j in range(i, len(bucket_keys)):
                cr2, p2 = bucket_keys[j]
                total_cr = cr1 + cr2
                if not _fits_budget(total_cr):
                    continue
                covered = set(p1) | set(p2)
                if not _covers_required_periods(covered):
                    continue

                items2 = trimmed[j]
                for a_idx, (s1, c1, o1) in enumerate(items1):
                    start_b = a_idx + 1 if i == j else 0
                    for b_idx in range(start_b, len(items2)):
                        s2, c2, o2 = items2[b_idx]
                        if c1["code"] == c2["code"]:
                            continue
                        plan_score = (s1 + s2) / 2.0
                        if plan_score < min_plan_score:
                            continue
                        if c1["code"] > c2["code"]:
                            left_c, left_o, left_s = c2, o2, s2
                            right_c, right_o, right_s = c1, o1, s1
                        else:
                            left_c, left_o, left_s = c1, o1, s1
                            right_c, right_o, right_s = c2, o2, s2
                        raw_plans.append(
                            (
                                float(plan_score),
                                [_fmt(left_c, left_o, left_s), _fmt(right_c, right_o, right_s)],
                                round(float(left_c["credits"] + right_c["credits"]), 2),
                                sorted(set(left_o["periods"]) | set(right_o["periods"])),
                                (left_c["code"], right_c["code"]),
                            )
                        )

        raw_plans.sort(key=lambda x: (-x[0], x[4]))

        seen_plans: set[tuple[str, ...]] = set()
        plans: list[dict[str, Any]] = []
        for plan_score, courses, total_credits, covered_periods, plan_key in raw_plans:
            if plan_key in seen_plans:
                continue
            seen_plans.add(plan_key)
            plans.append(
                {
                    "rank": len(plans) + 1,
                    "plan_score": round(float(plan_score), 4),
                    "total_credits": total_credits,
                    "covered_periods": covered_periods,
                    "courses": courses,
                }
            )
            if len(plans) >= top_k:
                break

        return {
            "method": method,
            "query": query,
            "constraints": constraints,
            "num_candidate_offerings": len(candidates),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "plans": plans,
        }


# 方便 Member 3 直接呼叫的模組級介面
_ENGINE_CACHE: dict[tuple[str, str | None, str], CourseSearchEngine] = {}


def rank_plans(
    query: str,
    constraints: dict[str, Any],
    method: SearchMethod = "semantic",
    db_path: str | Path = DEFAULT_DB_PATH,
    top_k: int = 10,
) -> dict[str, Any]:
    key = (str(Path(db_path).resolve()), constraints.get("school_prefix"), SEMANTIC_BACKEND)
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = CourseSearchEngine(
            db_path=db_path,
            school_prefix=constraints.get("school_prefix"),
            enable_semantic=method == "semantic",
        )
    engine = _ENGINE_CACHE[key]
    if method == "semantic" and engine.encoder is None:
        engine._init_semantic_index()
    return engine.rank_plans(query, constraints, method=method, top_k=top_k)
