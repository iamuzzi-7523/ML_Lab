import sqlite3
conn = sqlite3.connect("mllab.db")
cols = [r[1] for r in conn.execute("PRAGMA table_info(experiments)")]
print("experiments columns:", cols)
conn.close()
