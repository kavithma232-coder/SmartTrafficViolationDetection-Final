import sqlite3
import os

from datetime import datetime
from contextlib import contextmanager


class Database:

    # ==========================================
    # DATABASE CONFIGURATION
    # ==========================================

    def __init__(self):

        self.database_url = os.getenv("DATABASE_URL")

        self.use_postgres = bool(self.database_url)

        self.placeholder = (
            "%s" if self.use_postgres else "?"
        )

        if not self.use_postgres:

            os.makedirs(
                "database",
                exist_ok=True
            )

        self.create_table()

    # ==========================================
    # DATABASE CONNECTION
    # ==========================================

    @contextmanager
    def connect(self):

        if self.use_postgres:

            import psycopg

            connection = psycopg.connect(
                self.database_url,
                sslmode="require",
                connect_timeout=10
            )

        else:

            connection = sqlite3.connect(
                "database/violations.db",
                timeout=30
            )

        try:

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()

            raise

        finally:

            connection.close()

    # ==========================================
    # CREATE DATABASE TABLE
    # ==========================================

    def create_table(self):

        with self.connect() as connection:

            cursor = connection.cursor()

            # PostgreSQL database - Render

            if self.use_postgres:

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS violations (
                        id SERIAL PRIMARY KEY,
                        vehicle_id INTEGER,
                        violation_type TEXT,
                        timestamp TEXT,
                        image_path TEXT,
                        processing_batch_id TEXT
                    )
                """)

                cursor.execute("""
                    ALTER TABLE violations
                    ADD COLUMN IF NOT EXISTS
                    processing_batch_id TEXT
                """)

                cursor.execute("""
                    ALTER TABLE violations
                    ENABLE ROW LEVEL SECURITY
                """)

            # SQLite database - Local PyCharm

            else:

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

                cursor.execute(
                    "PRAGMA table_info(violations)"
                )

                columns = {
                    row[1]
                    for row in cursor.fetchall()
                }

                if "processing_batch_id" not in columns:

                    cursor.execute("""
                        ALTER TABLE violations
                        ADD COLUMN processing_batch_id TEXT
                    """)

    # ==========================================
    # NORMALIZE VEHICLE ID
    # ==========================================

    @staticmethod
    def normalize_vehicle_id(vehicle_id):

        if vehicle_id is None:

            return None

        # Convert binary vehicle IDs into integers

        if isinstance(
            vehicle_id,
            (bytes, bytearray, memoryview)
        ):

            raw = bytes(vehicle_id)

            if len(raw) not in (1, 2, 4, 8):

                raise ValueError(
                    "Unexpected vehicle ID format."
                )

            vehicle_id = int.from_bytes(
                raw,
                byteorder="little",
                signed=True
            )

        # Convert NumPy integers into Python integers

        vehicle_id = int(vehicle_id)

        # Validate PostgreSQL integer range

        if not -2147483648 <= vehicle_id <= 2147483647:

            raise ValueError(
                "Vehicle ID exceeds integer range."
            )

        return vehicle_id

    # ==========================================
    # ADD SINGLE VIOLATION
    # ==========================================

    def add_violation(
        self,
        vehicle_id,
        violation_type,
        image_path
    ):

        vehicle_id = self.normalize_vehicle_id(
            vehicle_id
        )

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        p = self.placeholder

        with self.connect() as connection:

            cursor = connection.cursor()

            cursor.execute(
                f"""
                INSERT INTO violations (
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path
                )
                VALUES ({p}, {p}, {p}, {p})
                """,
                (
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path
                )
            )

    # ==========================================
    # ADD MULTIPLE VIOLATIONS
    # ==========================================

    def add_violations(
        self,
        violations,
        batch_id=None
    ):

        p = self.placeholder

        normalized_violations = []

        for violation in violations:

            (
                vehicle_id,
                violation_type,
                timestamp,
                image_path
            ) = violation

            vehicle_id = self.normalize_vehicle_id(
                vehicle_id
            )

            normalized_violations.append(
                (
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path,
                    batch_id
                )
            )

        if not normalized_violations:

            return

        with self.connect() as connection:

            cursor = connection.cursor()

            cursor.executemany(
                f"""
                INSERT INTO violations (
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path,
                    processing_batch_id
                )
                VALUES ({p}, {p}, {p}, {p}, {p})
                """,
                normalized_violations
            )

    # ==========================================
    # GET ALL VIOLATIONS
    # ==========================================

    def get_violations(self):

        with self.connect() as connection:

            cursor = connection.cursor()

            cursor.execute("""
                SELECT
                    id,
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path,
                    processing_batch_id
                FROM violations
                ORDER BY id DESC
            """)

            return cursor.fetchall()

    # ==========================================
    # GET VIOLATIONS FOR SPECIFIC VIDEO BATCH
    # ==========================================

    def get_violations_for_batch(
        self,
        batch_id
    ):

        p = self.placeholder

        with self.connect() as connection:

            cursor = connection.cursor()

            cursor.execute(
                f"""
                SELECT
                    vehicle_id,
                    violation_type,
                    timestamp,
                    image_path
                FROM violations
                WHERE processing_batch_id = {p}
                ORDER BY id
                """,
                (batch_id,)
            )

            return cursor.fetchall()