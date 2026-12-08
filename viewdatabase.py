import sqlite3


connection = sqlite3.connect(
    "database/violations.db"
)


cursor = connection.cursor()


cursor.execute(
    "SELECT * FROM violations"
)


records = cursor.fetchall()


for record in records:

    print(record)


connection.close()