# Evaluation & Feedback API

This service provides endpoints for logging user feedback, evaluating response relevance, and tracking constraint violation rates.

## URL

```text
http://localhost:8000
```

---

## Endpoints

### 1. API Health Check

- **URL:** `/`
- **Method:** `GET`

#### Response (`200 OK`)

```json
{
  "Database status": "Accessible"
}
```

#### Response (`503 Service Unavailable`)

```json
{
  "detail": "Database unavailable: <error_details>"
}
```

---

### 2. Get Constraint Violation Rates

- **URL:** `/constraint_violation_rate`
- **Method:** `GET`

Retrieves the last 10 constraint violation rate entries from the database.

#### Response (`200 OK`)

```json
{
  "status": "success",
  "data": [
    {
      "id": 1,
      "created_at": "2026-12-15T16:00:00Z",
      "cvr": 0.25
    }
  ],
  "count": 1
}
```

---

### 3. Constraint Violation Rate

- **URL:** `/constraint_violation_rate`
- **Method:** `POST`
- **Content-Type:** `application/json`

**The constraints are:**

- max total credits 
- course language
- course level
- no exams
- project included

#### Request Body

**Example Request:**

```json
{
  "query": {
    "constraints": {
      "max_total_credits": 30,
      "course_language": "English",
      "course_level": "Advanced",
      "no_exam": true,
      "project_included": true
    }
  },
  "result": {
    "plans": [
      {
        "courses": [
          {
            "credits": 15,
            "course_language": "English",
            "course_level": "Advanced",
            "no_exams": true,
            "project_included": true
          }
        ]
      }
    ]
  }
}
```

#### Response (`200 OK`)

```json
{
  "id": 1,
  "created_at": "2026-12-15T16:00:00Z",
  "cvr": 0.0
}
```

---

### 4. Populate Random Constraint Violation Rates

- **URL:** `/constraint_violation_rate/rnd_populate`
- **Method:** `POST`

Populates the database with a specified number of random constraint violation rate entries (`1` to `1000`).

#### Query Parameters

- `amount` (integer, required): Number of random entries to generate (`1 <= amount <= 1000`).

**Example Request:**

```text
POST /constraint_violation_rate/rnd_populate?amount=5
```

#### Response (`200 OK`)

```json
{
  "status": "success",
  "data": [0.12, 0.84, 0.45, 0.03, 0.67],
  "count": 5
}
```

---

### 5. User Feedback

- **URL:** `/user_feedback`
- **Method:** `POST`
- **Content-Type:** `application/json`

#### Request Body

**Example Request:**

```json
{
  "query_id": "a83b19c2-42f1-4d18-8231-123456789abc",
  "rating": "good"
}
```

#### Response (`201 Created`)

```json
{
  "success": true,
  "message": "Feedback received"
}
```

#### Response (error)
```json
{
  "message": "An error occurred while processing the request."
}
```

---

### 6. Relevance Evaluation

- **URL:** `/relevance_evaluation`
- **Method:** `POST`
- **Content-Type:** `application/json`

#### Request Body

**Example Request:**

```json
{
  "query": INFERENCE REQUEST,
  "results": INFERENCE RESPONSE
}
```

#### Response (`200 OK`)

```json
{
  "success": true,
  "message": "Data received"
}
```

---

## Error Responses

**Example Error Payload:**

```json
{
  "status": "error",
  "error": {
    "code": "INVALID_PAYLOAD",
    "message": "The 'rating' field is required and must be an integer."
  }
}
```