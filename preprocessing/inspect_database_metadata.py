from pathlib import Path
import sqlite3
import pandas as pd
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "datasets" / "raw" / "ISL_CSLRT_Corpus"

print("\nSIGNBRIDGE - DATABASE METADATA INSPECTION")
print("=" * 65)

# --------------------------------------------------
# 1. Locate database files
# --------------------------------------------------

database_files = list(DATASET.rglob("*.db"))

print("\n1. DATABASE SUMMARY")
print("-" * 65)
print("Total database files:", len(database_files))

# --------------------------------------------------
# 2. Inspect database tables and schemas
# --------------------------------------------------

schema_counter = Counter()
database_results = []

for db_path in database_files:

    try:
        connection = sqlite3.connect(
            f"file:{db_path.as_posix()}?mode=ro",
            uri=True
        )

        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type='table'
        """)

        tables = cursor.fetchall()

        for (table_name,) in tables:

            cursor.execute(
                f'PRAGMA table_info("{table_name}")'
            )

            columns = cursor.fetchall()

            column_names = tuple(
                column[1] for column in columns
            )

            schema_counter[
                (table_name, column_names)
            ] += 1

            database_results.append({
                "database": str(db_path.relative_to(DATASET)),
                "table": table_name,
                "columns": ", ".join(column_names)
            })

        connection.close()

    except Exception as error:
        print("Could not inspect:", db_path.name, error)

# --------------------------------------------------
# 3. Display common database structures
# --------------------------------------------------

print("\n2. DATABASE TABLE STRUCTURES")
print("-" * 65)

if schema_counter:
    for (table, columns), count in schema_counter.most_common(20):
        print("\nTable:", table)
        print("Columns:", columns)
        print("Found in databases:", count)
else:
    print("No readable SQLite tables found.")

# --------------------------------------------------
# 4. Save inspection report
# --------------------------------------------------

output_dir = ROOT / "results" / "dataset_audit"
output_dir.mkdir(parents=True, exist_ok=True)

report_path = output_dir / "database_metadata_inventory.csv"

pd.DataFrame(database_results).to_csv(
    report_path,
    index=False
)

print("\nReport saved to:")
print(report_path)

print("\nINSPECTION COMPLETED")