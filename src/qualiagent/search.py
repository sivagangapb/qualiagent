"""
The librarian: given a complaint, find the most similar
past complaints and recalls in the database.

Test it:
    uv run python -m qualiagent.search
"""

from psycopg.rows import dict_row

from qualiagent.index import connect, embed


def search(text: str, make: str | None = None, model: str | None = None, k: int = 5) -> dict:
    """
    Returns {"complaints": [...], "recalls": [...]}, each a list of dicts
    sorted by similarity (1.0 = identical meaning, 0 = unrelated).

    Optional filters: open the right drawer first (make/model), then search inside it.
    """
    query_vec = embed([text])[0]
    params = {"q": query_vec, "k": k, "make": make, "model": model,
              "model_like": f"{model} %" if model else None}

    complaint_sql = """
        SELECT id, make, model, year, components, summary,
               1 - (embedding <=> %(q)s) AS similarity
        FROM complaints
        WHERE (%(make)s::text IS NULL OR make = %(make)s)
          AND (%(model)s::text IS NULL OR model = %(model)s)
        ORDER BY embedding <=> %(q)s
        LIMIT %(k)s
    """
    recall_sql = """
        SELECT id, make, components, vehicles, summary, consequence, remedy,
               1 - (embedding <=> %(q)s) AS similarity
        FROM recalls
        WHERE (%(make)s::text IS NULL OR make = %(make)s)
          AND (%(model_like)s::text IS NULL
               OR EXISTS (SELECT 1 FROM unnest(vehicles) v WHERE v LIKE %(model_like)s))
        ORDER BY embedding <=> %(q)s
        LIMIT %(k)s
    """

    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        # Without this, HNSW grabs ~40 nearest rows from ALL makes, THEN filters
        # → too few results when filtering (e.g. only 2 BMW). Iterative scan keeps
        # searching until k rows pass the filter, in correct order.
        cur.execute("SET hnsw.iterative_scan = strict_order")
        complaints = cur.execute(complaint_sql, params).fetchall()
        recalls = cur.execute(recall_sql, params).fetchall()
    return {"complaints": complaints, "recalls": recalls}


if __name__ == "__main__":
    query = "brake pedal feels soft and goes almost to the floor when stopping"
    results = search(query, make="BMW")

    print(f"QUERY: {query}\n")
    print("── similar complaints ──")
    for c in results["complaints"]:
        print(f"[{c['similarity']:.2f}] {c['model']} {c['year']} | "
              f"{', '.join(c['components'])} | {c['summary'][:90]}...")
    print("\n── related recalls ──")
    for r in results["recalls"]:
        print(f"[{r['similarity']:.2f}] {r['id']} | {', '.join(r['components'])} | "
              f"{r['summary'][:90]}...")