# Inference API

## Notes

William: I added this README file to inform how I expected it to look when creating the GUI and Evaluation API. Nothing is decided, just a suggestion. Let me know when you've decided for an architecture.

## URL

```text
http://localhost:81
```

---

## Endpoints

### Inference

* **URL:** `/inference`
* **Method:** `POST`
* **Content-Type:** `application/json`

#### Request Body

**Example Request:**

```json
{
  "learning_goal": "I want to learn about machine learning and robotics.",
  "periods": [1, 2],
  "constraints": {
    "max_total_credits": 15,
    "course_level": "advanced",
    "course_language": "english",
    "no_exams": true,
    "project_included": false,
  }
}
```

#### Response (`200 OK`)

```json
{
  "query_id": "a83b19c2-42f1-4d18-8231-123456789abc",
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
        },
        {
          "code": "DD2410",
          "name": "Introduction to Robotics",
          "credits": 7.5,
          "periods": [2],
          "course_level": "advanced",
          "course_language": "english",
          "no_exams": true,
          "project_included": true,
          "url": "https://www.kth.se/student/kurser/kurs/DD2410"
        }
      ]
    },
    {
      "rank": 2,
      "title": "Theoretical Machine Learning",
      "explanation": "This plan focuses on the mathematical and probabilistic foundations of machine learning.",
      "courses": [
        {
          "code": "DD2420",
          "name": "Probabilistic Graphical Models",
          "credits": 7.5,
          "periods": [1],
          "course_level": "advanced",
          "course_language": "english",
          "no_exams": true,
          "project_included": true,
          "url": "https://www.kth.se/student/kurser/kurs/DD2420"
        }
      ]
    }
  ]
}
```
