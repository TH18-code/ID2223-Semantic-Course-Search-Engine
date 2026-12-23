import statistics
import time
from search_backend import DEFAULT_DB_PATH, CourseSearchEngine

QUERIES = [
    "optimization and machine learning with strong theoretical foundations",
    "deep learning for medical imaging and healthcare data",
    "distributed systems, cloud infrastructure, and cybersecurity",
    "robotics, kinematics, control, and autonomous navigation",
    "sustainable energy systems and environmental modeling",
]

BASE_CONSTRAINTS = {
    "semester": "Spring 2027",
    "language": "English",
    "course_level": "Second cycle",
    "periods": [3, 4],
    "credit_budget": 15.0,
    "exact_credits": True,
    "require_all_periods": False,
}


def run_scope(label: str, school_prefix: str | None, runs: int = 10) -> None:
    engine = CourseSearchEngine(db_path=DEFAULT_DB_PATH, school_prefix=school_prefix, enable_semantic=True)
    device = str(getattr(engine.encoder, "device", "API")) if engine.encoder else "n/a"
    print(f"\n=== {label} (courses={len(engine.courses)}, offerings={len(engine.offerings)}, device={device}) ===")
    print(f"TF-IDF build: {engine.tfidf_build_sec:.3f}s | Semantic build: {engine.semantic_build_sec:.3f}s (cache_hit={engine.semantic_cache_hit})")

    for method in ("keyword", "semantic"):
        # Warm-up
        engine.rank_plans(QUERIES[0], BASE_CONSTRAINTS, method=method, top_k=5)

        times_ms = []
        cand_counts = set()
        for _ in range(runs):
            for q in QUERIES:
                t0 = time.perf_counter()
                res = engine.rank_plans(q, BASE_CONSTRAINTS, method=method, top_k=5)
                times_ms.append((time.perf_counter() - t0) * 1000)
                cand_counts.add(res["num_candidate_offerings"])

        times_ms.sort()
        p95_idx = min(len(times_ms) - 1, int(0.95 * len(times_ms)))
        print(
            f"  [{method:8s}] candidates={sorted(cand_counts)} | "
            f"median={statistics.median(times_ms):.2f} ms | "
            f"p95={times_ms[p95_idx]:.2f} ms | "
            f"mean={statistics.mean(times_ms):.2f} ms"
        )


if __name__ == "__main__":
    run_scope("Single-school (EECS)", school_prefix="EECS", runs=10)
    run_scope("Multi-school (All KTH)", school_prefix=None, runs=10)