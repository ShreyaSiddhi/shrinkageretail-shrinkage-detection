"""SQLite storage for processed results (swap the URL for PostgreSQL in production)."""
import os, sqlite3, pandas as pd

DB = "shrinkage.db"


def save(df, path=DB):
    with sqlite3.connect(path) as con:
        df.to_sql("records", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_store_sku ON records(store, sku)")


def exists(path=DB):
    return os.path.exists(path)


def load(path=DB):
    with sqlite3.connect(path) as con:
        return pd.read_sql("SELECT * FROM records", con, parse_dates=["date"])
