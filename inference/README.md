# Inference API (Search, Ranking & Plan Builder)

Backend module for **Dechi**: retrieves KTH courses from the SQLite database produced by Theo, applies hard constraints, builds two-course study plans, and serves them over FastAPI for the GUI and Evaluation API.

---

## Directory Structure

```text
inference/
├── api.py               # FastAPI service (/health, /inference, /rank-plans)
├── search_backend.py    # CourseSearchEngine, TF-IDF baseline, SentenceTransformers + caching, plan ranker
├── benchmark.py         # Cold/warm build & query latency benchmark (EECS vs. All KTH)
├── Dockerfile           # Container image definition (Python 3.11-slim, port 8001)
├── requirements.txt     # Python dependencies for inference_api
├── search_cache/        # Cached .npy embeddings and _meta.json (auto-generated)
└── README.md
```

---

## Quick Start

Set `SEMANTIC_BACKEND` at the top of `search_backend.py` to `"gemini"` (default) or `"minilm"`.
Gemini uses the existing 748-dimensional `course_info_collection` in `course_data/databases/course_vector_database`.
Set `GEMINI_API_KEY` in `.env` for Docker, or export it in the shell for local Python.
After changing the backend, rebuild the inference container with `docker compose up -d --build inference_api`.

### 1. Local Python (no Docker)

Run all commands from the **repository root** (`ID2223-Semantic-Course-Search-Engine/`):

```powershell
# Install dependencies
pip install -r inference/requirements.txt

# Run latency benchmark (run twice to measure cold build vs. warm cache hit)
python .\inference\benchmark.py

# Start FastAPI server on port 81 (matches William suggested URL)
uvicorn inference.api:app --reload --port 81
```

- Health check: `http://127.0.0.1:81/health`
- Interactive Swagger UI: `http://127.0.0.1:81/docs`

> Note: Visiting `http://127.0.0.1:81/` returns `404 Not Found` because no root route is defined.

### 2. Docker Compose

From the repository root:

```powershell
docker compose up --build inference_api
```

Relevant `docker-compose.yml` settings:

- **External URL (host / browser):** `http://localhost:81` (`ports: "81:8001"`)
- **Internal URL (from other Docker containers):** `http://inference_api:8001`
- **Database path:** `DATABASE_PATH=/data/databases/course_database` (mounted read-only from `./course_data:/data:ro`)
- **Vector database path:** `VECTOR_DB_PATH=/data/databases/course_vector_database` (inference opens a temporary writable copy of the mounted database)
- **Caches:**
  - `./inference/search_cache:/app/inference/search_cache` (reuses precomputed `.npy` embeddings)
  - `hf_cache:/app/.hf_cache` (persists downloaded Hugging Face model weights)
- **CORS:** Allows `http://localhost:5173` and `http://127.0.0.1:5173`.

---

## API Endpoints

### `GET /health`

Returns `{"status": "ok"}`.

### `POST /inference` (William / GUI-Compatible)

Matches the contract suggested in the GUI/Evaluation notes (`http://localhost:81/inference`). Maps `course_level` between friendly labels (`advanced`, `basic`, `phd`) and KTH cycle labels (`Second cycle`, `First cycle`, `Third cycle`), and lowercases `course_language`.

**Example Request:**

```json
{
  "learning_goal": "I want to learn about machine learning and robotics.",
  "periods": [3, 4],
  "constraints": {
    "max_total_credits": 15,
    "course_level": "advanced",
    "course_language": "english",
    "no_exams": true,
    "project_included": false,
    "exact_credits": true,
    "require_all_periods": false
  },
  "method": "semantic",
  "top_k": 5
}
```

**Example Response (`200 OK`):**

```json
{
  "plans": [
    {
      "rank": 1,
      "title": "Applied Machine Learning and Artificial Intelligence + AI for Learning",
      "explanation": "Combined semantic/keyword score: 0.4498 (15.0 credits, periods [3, 4]).",
      "courses": [
        {
          "code": "CM2011",
          "name": "Applied Machine Learning and Artificial Intelligence",
          "credits": 7.5,
          "periods": [3],
          "course_level": "advanced",
          "course_language": "english",
          "no_exams": true,
          "project_included": true,
          "url": "[https://www.kth.se/student/kurser/kurs/CM2011?l=en](https://www.kth.se/student/kurser/kurs/CM2011?l=en)"
        },
        {
          "code": "DM2731",
          "name": "AI for Learning",
          "credits": 7.5,
          "periods": [4],
          "course_level": "advanced",
          "course_language": "english",
          "no_exams": true,
          "project_included": true,
          "url": "[https://www.kth.se/student/kurser/kurs/DM2731?l=en](https://www.kth.se/student/kurser/kurs/DM2731?l=en)"
        }
      ]
    }
  ]
}
```

### `POST /rank-plans` (Internal / Evaluation Format)

Exposes full course metadata (`department`, `campus`, `period_details`, `prerequisites`, `eligibility`, `description`, `course_content`, `learning_outcomes`, `schedule_url`, per-course `score`, `plan_score`, `num_candidate_offerings`, and `latency_ms`) for debugging and evaluation. Accepts `query`, `constraints` (`semester`, `language`, `course_level`, `periods`, `credit_budget`, `exact_credits`, `require_all_periods`, `school_prefix`, `campus`), `method` (`"keyword"` | `"semantic"`), and `top_k`.

> Note: `Constraints.require_all_periods` in `/rank-plans` currently defaults to `true`, while `InferenceConstraints.require_all_periods` in `/inference` and `search_backend.py` defaults to `false`. Aligning both to `false` is recommended if consistent default behavior is needed.

---

## Design Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Data Source** | `course_data/databases/course_database` (env override via `DATABASE_PATH`) | Reads Theo's SQLite (`Courses` + `Offerings`, 4,784 courses imported; 583 Spring 2027 EN MSc offerings, 141 in EECS). |
| **Keyword Baseline** | `scikit-learn` TF-IDF (`stop_words="english"`, `ngram_range=(1, 2)`, `sublinear_tf=True`) | L2-normalized dot product gives cosine similarity; shares identical corpus text and filters with semantic search for fair comparison. |
| **Semantic Search** | Gemini/Chroma or `SentenceTransformers` (`all-MiniLM-L6-v2`) | Select the backend in `search_backend.py`. Gemini queries the precomputed information collection with `RETRIEVAL_QUERY`; MiniLM uses its local index. |
| **Embedding Cache** | `.npy` + `_meta.json` (`model_name`, SHA-256 `corpus_hash`, `num_courses`) | Automatically invalidates and rebuilds when the corpus or model changes; cuts full-KTH startup from 71.56 s to 0.79 s on CPU. |
| **Indexed Text Fields** | `name` (×2 for title weight), `code`, `main_subject`, `department`, `description`, `course_content`, `learning_outcomes` | Missing/`None` fields are safely treated as empty strings. |
| **Plan Builder** | Two-course combinations bucketed by `(credits, periods)` (top `top_k + 5` per bucket) | Avoids naive $O(N^2)$ pairing over the full catalog while preserving exact top-K ranking; `plan_score` is the mean of the two course scores. |
| **Period Coverage** | `require_all_periods=False` by default (configurable per request) | Allows combinations inside the requested periods even if they only occupy one period (e.g., both in P4). Set `true` to require the union to cover all requested periods. |
| **Exam / Project Flags** | Stored `Courses.has_exam` and `Courses.has_project` classifications | SQLite `NULL` is preserved as an unknown label. Confidence scores are loaded from the database. |
| **Filter Semantics (`no_exams` / `project_included`)** | Filters strictly only when set to `true` | Passing `false` or `null` currently leaves the constraint unfiltered. |
| **Cross-Semester & Cancelled Courses** | Exact `semester` match; excludes `is_cancelled=1` and `is_discontinued=1` | Keeps single-semester 15 hp plans unambiguous. |
| **Port & Integration** | FastAPI on `"81:8001"` (host port 81, container port 8001) | Matches William's suggested `http://localhost:81` without requiring root privileges inside the container. |

---

## Latency Benchmark Results

Measured on **CPU** (`all-MiniLM-L6-v2`) using `inference/benchmark.py` with 5 queries × 10 runs (`Spring 2027`, `English`, `Second cycle`, `periods=[3, 4]`, `credit_budget=15.0`, `exact_credits=True`, `require_all_periods=False`, `top_k=5`).

### Index Build Time (Cold vs. Warm Cache)

| Scope | Courses / Offerings | TF-IDF Build | Semantic Cold (`cache_hit=False`) | Semantic Warm (`cache_hit=True`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single-school (EECS)** | 818 / 951 | 0.255 s | 23.641 s | 0.934 s | ~25× |
| **Multi-school (All KTH)** | 4,784 / 3,839 | 1.143 s | 71.561 s | 0.794 s | ~90× |

*(TF-IDF times are from the second run; warm semantic times still include loading model weights.)*

### Warm Query Latency (Filter + Score + Two-Course Pairing)

| Scope | Candidate Offerings | Method | Median | P95 | Mean |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Single-school (EECS)** | 130 | Keyword (TF-IDF) | 1.42 ms | 3.21 ms | 2.00 ms |
| **Single-school (EECS)** | 130 | Semantic (MiniLM) | 6.62 ms | 9.98 ms | 6.97 ms |
| **Multi-school (All KTH)** | 448 | Keyword (TF-IDF) | 4.44 ms | 6.17 ms | 4.55 ms |
| **Multi-school (All KTH)** | 448 | Semantic (MiniLM) | 11.01 ms | 15.63 ms | 11.54 ms |

Scaling from a single school (130 candidate offerings) to all of KTH (448 candidate offerings, ~3.4×) keeps P95 warm query latency under **16 ms** for semantic search and **7 ms** for keyword search.

---

## Known Limitations & Handoff Notes

1. **Scraper data gaps:** Three KTH courses (`AI161X`, `AI1525`, `AI1515`) failed with HTTP 500 during scraping and are absent from the database. Cross-semester offerings labeled under an earlier `semester` (e.g., `Autumn 2026` spanning into Spring 2027) are excluded when filtering by `Spring 2027`.
2. **Heuristic exam/project flags:** `_EXAM_RE` (`TEN*`, `KON*`, `written exam`, `oral exam`, `final exam`, `home exam`, `take-home exam`, `tentamen`) and `_PROJECT_RE` (`PRO*`, `XUPP`, `project`, `projekt`, `degree project`) are rule-based approximations on `examination`. Spot-check edge cases (e.g., `DD2352`) before relying on them in automated evaluation.
3. **Top-K diversity:** A single high-scoring course (e.g., `DD2424`) can appear in multiple top-ranked pairs because `plan_score` averages individual scores without a diversity penalty.
4. **Cross-campus pairings:** Plans may mix campuses (e.g., `KTH Campus` and `KTH Flemingsberg`) unless `campus` is filtered or surfaced in the UI.
5. **Open items to confirm with William:**
   - Whether `project_included: false` should stay permissive or strictly exclude project courses.
   - Whether `title` and `explanation` should stay template-based from `/inference` or be rewritten by the LLM layer.
   - Whether single-course plans should ever be returned (currently fixed to two-course combinations).
   - Existing `docker-compose.yml` mismatch: `gui` sets `VOTE_API_URL: http://localhost:80`, while `eval_api` exposes `8000:80`.
