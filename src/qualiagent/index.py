"""
Block 2 – Build the searchable archive.

1. Hold out 50 complaints as the exam (BEFORE indexing → no data leakage)
2. Turn every complaint/recall text into 384 numbers (embeddings)
3. Store text + numbers in Postgres/pgvector

Run from the project root (Docker DB must be running):
    uv run python -m qualiagent.index
"""

from pathlib import Path

import pandas as pd
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

# ── Settings ──────────────────────────────────────────────────────────────
DB_URL = "postgresql://postgres:postgres@localhost:5432/qualiagent"
MODEL_NAME = "BAAI/bge-small-en-v1.5"   # 384 numbers per text
PROCESSED_DIR = Path("data/processed")
EVAL_SIZE = 50
SEED = 42                               # same "random" exam every run


# ── Shared helpers (search.py uses these too) ─────────────────────────────
_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model once, reuse it afterwards."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts) -> list:
    """Text → list of 384 numbers. normalize=True lets us use cosine similarity."""
    texts = list(texts)
    return get_model().encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 100,
    )


def connect() -> psycopg.Connection:
    """Open a database connection with pgvector switched on."""
    conn = psycopg.connect(DB_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)  # lets Python send/receive vectors
    return conn


# ── Step 1: the exam questions ────────────────────────────────────────────
def split_eval(complaints: pd.DataFrame):
    """
    Pick 50 complaints for the exam and remove them from the archive.
    Skip complaints labelled only 'UNKNOWN OR OTHER' — there's no right answer for those.
    """
    usable = complaints[
        complaints["components"].apply(
            lambda c: len(c) > 0 and set(c) != {"UNKNOWN OR OTHER"}
        )
    ]
    eval_set = usable.sample(n=EVAL_SIZE, random_state=SEED)
    index_set = complaints.drop(eval_set.index)
    return index_set, eval_set


# ── Step 3: database tables ───────────────────────────────────────────────
def create_tables(conn) -> None:
    conn.execute("DROP TABLE IF EXISTS complaints")
    conn.execute("DROP TABLE IF EXISTS recalls")
    conn.execute("""
        CREATE TABLE complaints (
            id          TEXT PRIMARY KEY,
            make        TEXT,
            model       TEXT,
            year        INT,
            components  TEXT[],
            summary     TEXT,
            embedding   VECTOR(384)
        )
    """)
    conn.execute("""
        CREATE TABLE recalls (
            id           TEXT PRIMARY KEY,
            make         TEXT,
            components   TEXT[],
            vehicles     TEXT[],
            summary      TEXT,
            consequence  TEXT,
            remedy       TEXT,
            embedding    VECTOR(384)
        )
    """)


def create_indexes(conn) -> None:
    """HNSW = a 'shortcut map' so nearest-neighbour search stays fast as data grows."""
    conn.execute("CREATE INDEX ON complaints USING hnsw (embedding vector_cosine_ops)")
    conn.execute("CREATE INDEX ON recalls USING hnsw (embedding vector_cosine_ops)")


# ── Main ──────────────────────────────────────────────────────────────────
def main() -> None:
    complaints = pd.read_parquet(PROCESSED_DIR / "complaints.parquet")
    recalls = pd.read_parquet(PROCESSED_DIR / "recalls.parquet")

    # 1. Exam first — before anything touches the database
    index_set, eval_set = split_eval(complaints)
    eval_set.to_parquet(PROCESSED_DIR / "eval_set.parquet", index=False)
    print(f"held out {len(eval_set)} complaints for the exam → eval_set.parquet")
    print("exam mix:", eval_set["make"].value_counts().to_dict())

    # 2. Embeddings
    print(f"\nembedding {len(index_set):,} complaints ...")
    complaint_vecs = embed(index_set["summary"])

    print(f"embedding {len(recalls):,} recalls ...")
    recall_texts = (
        recalls["component_raw"] + ". "
        + recalls["summary"] + " Consequence: "
        + recalls["consequence"]
    )
    recall_vecs = embed(recall_texts)

    # 3. Store in Postgres
    with connect() as conn:
        create_tables(conn)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO complaints VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (r.complaint_id, r.make, r.model, int(r.year),
                     list(r.components), r.summary, vec)
                    for r, vec in zip(index_set.itertuples(), complaint_vecs)
                ],
            )
            cur.executemany(
                "INSERT INTO recalls VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (r.campaign_id, r.make, list(r.components), list(r.vehicles),
                     r.summary, r.consequence, r.remedy, vec)
                    for r, vec in zip(recalls.itertuples(), recall_vecs)
                ],
            )
        create_indexes(conn)

        n_c = conn.execute("SELECT count(*) FROM complaints").fetchone()[0]
        n_r = conn.execute("SELECT count(*) FROM recalls").fetchone()[0]

    print("\n" + "=" * 50)
    print(f"in database: {n_c:,} complaints | {n_r:,} recalls")
    print("next: uv run python -m qualiagent.search")


if __name__ == "__main__":
    main()