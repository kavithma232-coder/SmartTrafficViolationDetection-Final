import sqlite3
import os

from datetime import datetime


class Database:

    def __init__(self):

        os.makedirs("database", exist_ok=True)

        self.connection = sqlite3.connect(
            "database/violations.db",
            check_same_thread=False
        )

        self.create_table()


    def create_table(self):

        cursor = self.connection.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS violations (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            vehicle_id INTEGER,

            violation_type TEXT,

            timestamp TEXT,

            image_path TEXT,

            processing_batch_id TEXT

        )
        """)

        cursor.execute("PRAGMA table_info(violations)")
        columns = {row[1] for row in cursor.fetchall()}
        if "processing_batch_id" not in columns:
            cursor.execute(
                "ALTER TABLE violations ADD COLUMN processing_batch_id TEXT"
            )

        self.connection.commit()


    def add_violation(self, vehicle_id, violation_type, image_path):

        cursor = self.connection.cursor()

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        cursor.execute("""

        INSERT INTO violations
        (vehicle_id, violation_type, timestamp, image_path)

        VALUES (?, ?, ?, ?)

        """, (

            vehicle_id,
            violation_type,
            timestamp,
            image_path

        ))

        self.connection.commit()

    def add_violations(self, violations, batch_id=None):

        with self.connection:

            self.connection.executemany(
                """
                INSERT INTO violations
                (
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path,
                    processing_batch_id
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                [(*violation, batch_id) for violation in violations],
            )


    def get_violations(self):

        cursor = self.connection.cursor()

        cursor.execute(
            "SELECT * FROM violations ORDER BY id DESC"
        )

        return cursor.fetchall()


    def get_violations_for_batch(self, batch_id):

        cursor = self.connection.cursor()

        cursor.execute(
            """
            SELECT vehicle_id, violation_type, timestamp, image_path
            FROM violations
            WHERE processing_batch_id = ?
            ORDER BY id
            """,
            (batch_id,),
        )

        return cursor.fetchall()