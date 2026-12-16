# Evaluation & Feedback API

This service provides endpoints for logging user feedback, evaluating study plan relevance using Gemini, tracking constraint violation rates, and retrieving evaluation entries and summary statistics.

## Todo

- [x] ...

## URL

```text
http://localhost:8000
```

## Configuration

- `DATABASE_URL`: SQLAlchemy database connection URL. Defaults to `sqlite:///./app.db` (relative to the working directory).
- `GEMINI_API_KEY`: API key used for LLM relevance scoring. Loaded from the environment or a `.env` file. **Currently required for successful automated evaluations** (see Known Limitations).
- CORS allows browser requests from `http://localhost:5173`. Other origins must be added explicitly.
- The `evaluations` table is created at startup if it does not exist. An accessible database is required for startup; existing tables are not automatically migrated.

Interactive API documentation: `http://localhost:8000/docs` (OpenAPI schema: `/openapi.json`).

---

## Endpoints

### 1. API Health Check

- **URL:** `/status`
- **Method:** `GET`

Checks the evaluation API and database connection and reports whether Gemini is enabled.

#### Response (`200 OK`)

```json
{
  "evaluation_api": true,
  "database_status": true,
  "gemini_status": true
}
```

`gemini_status` indicates whether a Gemini API key was configured, not whether the key is valid or the Gemini service is reachable. If no key is configured, this field is `false`. A failed database check returns HTTP 503 rather than a response with `database_status: false`.

#### Response (`503 Service Unavailable`)

```json
{
  "detail": "Database unavailable: <error_details>"
}
```

---

### 2. User Feedback

- **URL:** `/user_feedback`
- **Method:** `POST`
- **Content-Type:** `application/json`

Updates an existing evaluation database entry with user feedback (`-1` = bad, `0` = neutral, or `1` = good). The ID must be the one returned by `/automated_eval`. Repeated requests for the same ID overwrite the previous feedback; they do not create a new entry. Feedback is initially `null` until submitted.

#### Request Body

**Example Request:**

```json
{
  "id": 1,
  "user_feedback": 1.0
}
```

#### Response (`200 OK`)

```json
{
  "status": "success",
  "message": "Feedback received"
}
```

#### Response (`404 Not Found`)

```json
{
  "detail": "Evaluation entry with id 1 not found"
}
```

---

### 3. Automated Evaluation

- **URL:** `/automated_eval`
- **Method:** `POST`
- **Content-Type:** `application/json`

Stores the user query, inference result, and retrieval method in the database while automatically computing the **Constraint Violation Rate (CVR)** and the **LLM Relevance Score** (via `gemini-3.5-flash-lite`).

Evaluation is performed synchronously before the entry is stored. The caller should keep the returned `id` to submit user feedback later. Each successful request creates a new entry.

**The evaluated constraints are:**

- `max_total_credits`: violated if any plan exceeds the credit limit.
- `course_level`: violated if any course does not match the requested level.
- `course_language`: violated if any course does not match the requested language.
- `no_exams`: only evaluated if `true`; violated if any course has exams.
- `project_included`: only evaluated if `true`; violated if any course does not include a project.

CVR is the number of violated active constraints divided by the number of active constraints. Each constraint can contribute at most one violation across all plans; this is not an average of per-course or per-plan violations. Lower is better (`0.0` = no detected violations, `1.0` = all active constraints violated). If there are no applicable constraints or no plans, the result is `0.0`.

The LLM relevance score uses the learning goal and the plans' ranks, titles, explanations, course codes and course names. It evaluates topic relevance, not constraint compliance. Higher is better, with possible scores of `0.0`, `0.25`, `0.5`, `0.75` and `1.0`.

#### Request Body

- `user_query`: requires `learning_goal` (string) and `periods` (list of integers). `constraints` and all individual constraint fields are optional and default to `null`.
- `inference_result`: requires a `plans` array. Every plan requires all fields shown below, as does every course.
- `retrieval_method`: required; must be exactly `"keyword"`, `"semantic"`, or `"hybrid"`.

Course levels and languages are compared as exact strings. Use matching values in the query and course data, or omit/set a constraint to `null` if no restriction is intended. In particular, do not send `"both"` for an unrestricted course level. The requested periods are stored but are not evaluated by CVR.

**Example Request:**

```json
{
  "user_query": {
    "learning_goal": "I want to learn about machine learning and robotics.",
    "periods": [1, 2],
    "constraints": {
      "max_total_credits": 15,
      "course_level": "advanced",
      "course_language": "english",
      "no_exams": true,
      "project_included": false
    }
  },
  "inference_result": {
    "plans": [
      {
        "rank": 1,
        "title": "Applied Machine Learning and Robotics",
        "explanation": "This plan combines deep learning with practical robotics applications.",
        "courses": [
          {
            "code": "DD2424",
            "name": "Deep Learning in Data Science",
            "credits": 7.5,
            "periods": [1],
            "course_level": "advanced",
            "course_language": "english",
            "no_exams": true,
            "project_included": true,
            "url": "https://www.kth.se/student/kurser/kurs/DD2424"
          }
        ]
      }
    ]
  },
  "retrieval_method": "hybrid"
}
```

#### Response (`200 OK`)

```json
{
  "status": "success",
  "id": 1,
  "cvr": 0.0,
  "llm_relevance_score": 0.5,
  "retrieval_method": "hybrid"
}
```

The relevance score above is illustrative; the actual score is determined by Gemini.

#### Response (`502 Bad Gateway`)

```json
{
  "detail": "Gemini evaluation failed: <error_details>"
}
```

If Gemini raises an API error, the request fails and no evaluation entry is stored.

---

### 4. Get Evaluation Entries

- **URL:** `/evaluation_entries`
- **Method:** `GET`

Returns the most recent evaluation entries, optionally filtered by retrieval method, ordered by creation time (newest first). Also returns summary statistics for the returned entries only, not for the entire database.

#### Query Parameters

- `amount` (integer, optional, default: `10`): maximum number of entries to return. Use a positive integer; no positive minimum or maximum is currently enforced by the API.
- `retrieval_method` (string, optional, default: `"any"`): `"any"`, `"keyword"`, `"semantic"`, or `"hybrid"`. The `"any"` option includes all retrieval methods.

**Example Request:**

```text
GET /evaluation_entries?amount=10&retrieval_method=hybrid
```

#### Response (`200 OK`)

```json
{
  "status": "success",
  "data": [
    {
      "id": 2,
      "created_at": "2026-12-16T12:05:00",
      "retrieval_method": "hybrid",
      "cvr": 0.5,
      "llm_relevance_score": 0.75,
      "user_feedback": 1.0
    },
    {
      "id": 1,
      "created_at": "2026-12-16T12:00:00",
      "retrieval_method": "hybrid",
      "cvr": 0.0,
      "llm_relevance_score": 0.5,
      "user_feedback": -1.0
    }
  ],
  "count": 2,
  "cvr": {
    "min": 0.0,
    "max": 0.5,
    "mean": 0.25,
    "std": 0.3535533905932738
  },
  "llm_relevance_score": {
    "min": 0.5,
    "max": 0.75,
    "mean": 0.625,
    "std": 0.1767766952966369
  },
  "user_feedback": {
    "min": -1.0,
    "max": 1.0,
    "mean": 0.0,
    "std": 1.4142135623730951
  }
}
```

- `count` is the number of entries returned, not the total number of matching database entries.
- `data` contains IDs, timestamps, retrieval methods and scores. The stored full user queries and inference results are not returned.
- Statistics ignore `null` values independently for each metric; neutral feedback (`0.0`) is included.
- `std` is the sample standard deviation (denominator `n - 1`). At least two non-null values are required per metric (see Known Limitations).
- If a metric has no non-null values, it returns `{"min": null, "max": null, "mean": 0.0, "std": 0.0}`. A mean of zero in this case indicates missing data, not an observed score.
- If no entries match, `data` is an empty array, `count` is `0`, and all three metrics use the above defaults.

To compare retrieval methods separately, request this endpoint once per method.

#### Response (`400 Bad Request`)

For an invalid retrieval method:

```json
{
  "detail": "Invalid retrieval_method unknown. Allowed formats: \"any\", \"keyword\", \"semantic\", \"hybrid\""
}
```

---

## Error Responses

FastAPI returns standard JSON error payloads:

- `422 Unprocessable Entity`: invalid or missing required request fields, invalid feedback values, invalid automated evaluation retrieval methods, or a non-integer `amount`.
- `400 Bad Request`: invalid retrieval method filter or database error when inserting an evaluation entry.
- `404 Not Found`: feedback ID does not exist (or route does not exist).
- `500 Internal Server Error`: database error while updating feedback, failure while fetching entries/statistics, or another unhandled server error.
- `502 Bad Gateway`: Gemini API error during automated evaluation.
- `503 Service Unavailable`: database unavailable during the health check.

**Example Error Payload:**

```json
{
  "detail": "Failed inserting data for evaluation: <error_details>"
}
```

Unhandled exceptions may return a plain-text 500 response instead of a JSON error payload.

