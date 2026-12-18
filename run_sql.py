import sqlite3, pandas as pd

con = sqlite3.connect("data/sales.db")
text = open("queries.sql").read()
for block in text.split(";"):
    block = block.strip()
    if not block:
        continue
    title = block.splitlines()[0]
    print("\n" + title)
    print(pd.read_sql(block, con).to_string(index=False))