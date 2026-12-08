import base64
import binascii
import hashlib
import hmac
import os
import re
import secrets
import sqlite3

from contextlib import contextmanager
from typing import Dict, Generator, List, Optional


PASSWORD_HASH_ITERATIONS = 600_000

ROLES = ("admin", "traffic_officer", "supervisor")

EMAIL_PATTERN = r"[^@\s]+@[^@\s]+\.[^@\s]+"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(
    BASE_DIR, "database", "users.db"
)


class LastActiveAdministratorError(Exception):
    """Raised when an operation would leave no active administrator."""


def hash_password(password: str) -> str:

    salt = secrets.token_bytes(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_HASH_ITERATIONS,
    )

    encoded_salt = base64.urlsafe_b64encode(
        salt
    ).decode("ascii")

    encoded_hash = base64.urlsafe_b64encode(
        password_hash
    ).decode("ascii")

    return (
        f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}"
        f"${encoded_salt}${encoded_hash}"
    )


def verify_password(
    password: str,
    stored_hash: str
) -> bool:

    try:

        algorithm, iterations_text, encoded_salt, encoded_hash = (
            stored_hash.split("$")
        )

        if algorithm != "pbkdf2_sha256":
            return False

        iterations = int(iterations_text)

        if iterations <= 0:
            return False

        salt = base64.urlsafe_b64decode(
            encoded_salt.encode("ascii")
        )

        expected_hash = base64.urlsafe_b64decode(
            encoded_hash.encode("ascii")
        )

        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )

        return hmac.compare_digest(
            actual_hash,
            expected_hash
        )

    except (
        AttributeError,
        ValueError,
        TypeError,
        binascii.Error,
    ):

        return False


class _PostgresConnection:

    """Translate SQLite SQL statements for PostgreSQL."""

    def __init__(self, connection):

        self.connection = connection

    def execute(self, sql, params=()):

        if sql.strip() == "BEGIN IMMEDIATE":

            return self.connection.execute(
                "LOCK TABLE users IN SHARE ROW EXCLUSIVE MODE"
            )

        sql = sql.replace(
            "email = ? COLLATE NOCASE",
            "lower(email) = lower(?)"
        )

        sql = sql.replace(
            "username = ? COLLATE NOCASE",
            "lower(username) = lower(?)"
        )

        return self.connection.execute(
            sql.replace("?", "%s"),
            params
        )


class AuthStore:

    """Manages administrator and operator accounts."""

    def __init__(
        self,
        path: str = DATABASE_PATH
    ) -> None:

        self.path = path

        self.database_url = os.getenv("DATABASE_URL")

        self.use_postgres = bool(self.database_url)

        if self.use_postgres:

            self._create_postgres_table()

            return

        database_directory = os.path.dirname(
            os.path.abspath(path)
        )

        os.makedirs(
            database_directory,
            exist_ok=True
        )

        with self._connection() as connection:

            table = connection.execute(
                """
                SELECT sql
                FROM sqlite_master
                WHERE type = 'table'
                AND name = 'users'
                """
            ).fetchone()

            if table is None:

                self._create_users_table(
                    connection,
                    "users"
                )

            else:

                self._migrate_users_table(
                    connection,
                    table["sql"]
                )

    def _create_postgres_table(self):

        with self._connection() as connection:

            connection.execute(
                "SELECT pg_advisory_xact_lock(73190211)"
            )

            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (

                    id SERIAL PRIMARY KEY,

                    username TEXT NOT NULL,

                    email TEXT,

                    display_name TEXT NOT NULL,

                    password_hash TEXT NOT NULL,

                    role TEXT NOT NULL
                        CHECK (
                            role IN (
                                'admin',
                                'traffic_officer',
                                'supervisor'
                            )
                        ),

                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK (is_active IN (0, 1)),

                    created_at TEXT NOT NULL
                        DEFAULT (CURRENT_TIMESTAMP::text)

                )
            """)

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                users_username_ci
                ON users (lower(username))
            """)

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                users_email_ci
                ON users (lower(email))
            """)

            connection.execute("""
                ALTER TABLE users
                ENABLE ROW LEVEL SECURITY
            """)

    @staticmethod
    def _create_users_table(
        connection: sqlite3.Connection,
        table_name: str
    ) -> None:

        connection.execute(
            f"""
            CREATE TABLE {table_name} (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                username TEXT NOT NULL UNIQUE COLLATE NOCASE,

                email TEXT UNIQUE COLLATE NOCASE,

                display_name TEXT NOT NULL,

                password_hash TEXT NOT NULL,

                role TEXT NOT NULL
                    CHECK (
                        role IN (
                            'admin',
                            'traffic_officer',
                            'supervisor'
                        )
                    ),

                is_active INTEGER NOT NULL DEFAULT 1
                    CHECK (is_active IN (0, 1)),

                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP

            )
            """
        )

    @staticmethod
    def _migrate_users_table(
        connection: sqlite3.Connection,
        table_sql: str
    ) -> None:

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(users)"
            )
        }

        schema = table_sql.lower()

        if "email" in columns and all(
            f"'{role}'" in schema
            for role in ROLES
        ):

            return

        connection.execute("BEGIN IMMEDIATE")

        rows = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM users"
            )
        ]

        AuthStore._create_users_table(
            connection,
            "users_migrated"
        )

        for user in rows:

            username = user["username"]

            role = user["role"]

            is_active = user["is_active"]

            if role == "user" or role not in ROLES:

                role = "supervisor"

                is_active = 0

            email = user.get("email")

            if email and not re.fullmatch(
                EMAIL_PATTERN,
                email
            ):

                email = None

            if not email and re.fullmatch(
                EMAIL_PATTERN,
                username
            ):

                email = username.lower()

            connection.execute(
                """
                INSERT INTO users_migrated (

                    id,
                    username,
                    email,
                    display_name,
                    password_hash,
                    role,
                    is_active,
                    created_at

                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user["id"],
                    username,
                    email,
                    user["display_name"],
                    user["password_hash"],
                    role,
                    is_active,
                    user.get("created_at"),
                ),
            )

        connection.execute("DROP TABLE users")

        connection.execute(
            "ALTER TABLE users_migrated RENAME TO users"
        )

    @contextmanager
    def _connection(self):

        if self.use_postgres:

            import psycopg

            from psycopg.rows import dict_row

            try:

                with psycopg.connect(

                    self.database_url,

                    sslmode="require",

                    connect_timeout=10,

                    row_factory=dict_row

                ) as connection:

                    yield _PostgresConnection(connection)

            except psycopg.IntegrityError as exc:

                raise sqlite3.IntegrityError(
                    "Database constraint violation"
                ) from exc

            return

        connection = sqlite3.connect(
            self.path,
            timeout=10
        )

        connection.row_factory = sqlite3.Row

        try:

            with connection:

                yield connection

        finally:

            connection.close()

    @staticmethod
    def _as_dict(
        row
    ) -> Optional[Dict[str, object]]:

        return dict(row) if row is not None else None

    def has_users(self) -> bool:

        with self._connection() as connection:

            row = connection.execute(
                "SELECT 1 FROM users LIMIT 1"
            ).fetchone()

            return row is not None

    def create_first_admin(
        self,
        email: str,
        display_name: str,
        password_hash: str
    ) -> bool:

        # Cloud administrator accounts must be
        # provisioned through the private migration.

        if self.use_postgres:

            return False

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            existing_user = connection.execute(
                "SELECT 1 FROM users LIMIT 1"
            ).fetchone()

            if existing_user is not None:

                return False

            connection.execute(
                """
                INSERT INTO users (

                    username,
                    email,
                    display_name,
                    password_hash,
                    role

                )
                VALUES (?, ?, ?, ?, 'admin')
                """,
                (
                    email,
                    email,
                    display_name,
                    password_hash
                ),
            )

            return True

    def get_user_by_login(
        self,
        email_or_legacy_username: str
    ) -> Optional[Dict[str, object]]:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM users
                WHERE email = ? COLLATE NOCASE
                    OR (
                        email IS NULL
                        AND username = ? COLLATE NOCASE
                    )
                LIMIT 1
                """,
                (
                    email_or_legacy_username,
                    email_or_legacy_username
                ),
            ).fetchone()

            return self._as_dict(row)

    def get_user_by_id(
        self,
        user_id: int
    ) -> Optional[Dict[str, object]]:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

            return self._as_dict(row)

    def list_users(self) -> List[Dict[str, object]]:

        with self._connection() as connection:

            rows = connection.execute(
                """
                SELECT

                    id,
                    username,
                    email,
                    display_name,
                    role,
                    is_active,
                    created_at

                FROM users

                ORDER BY id
                """
            ).fetchall()

            return [dict(row) for row in rows]

    def create_user(
        self,
        email: str,
        display_name: str,
        password_hash: str,
        role: str
    ) -> None:

        if role not in ROLES:

            raise ValueError("Invalid user role.")

        with self._connection() as connection:

            connection.execute(
                """
                INSERT INTO users (

                    username,
                    email,
                    display_name,
                    password_hash,
                    role

                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    email,
                    email,
                    display_name,
                    password_hash,
                    role
                ),
            )

    def update_user(
        self,
        user_id: int,
        email: str,
        display_name: str,
        role: str,
        password_hash: Optional[str] = None
    ) -> None:

        if role not in ROLES:

            raise ValueError("Invalid user role.")

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            user = connection.execute(
                """
                SELECT role, is_active
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

            if user is None:

                raise LookupError(
                    "User account no longer exists."
                )

            if (
                user["role"] == "admin"
                and user["is_active"]
                and role != "admin"
            ):

                active_admins = connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM users
                    WHERE role = 'admin'
                    AND is_active = 1
                    """
                ).fetchone()["total"]

                if active_admins <= 1:

                    raise LastActiveAdministratorError()

            if password_hash is None:

                connection.execute(
                    """
                    UPDATE users

                    SET username = ?,
                        email = ?,
                        display_name = ?,
                        role = ?

                    WHERE id = ?
                    """,
                    (
                        email,
                        email,
                        display_name,
                        role,
                        user_id
                    ),
                )

            else:

                connection.execute(
                    """
                    UPDATE users

                    SET username = ?,
                        email = ?,
                        display_name = ?,
                        role = ?,
                        password_hash = ?

                    WHERE id = ?
                    """,
                    (
                        email,
                        email,
                        display_name,
                        role,
                        password_hash,
                        user_id
                    ),
                )

    def set_user_active(
        self,
        user_id: int,
        is_active: bool
    ) -> None:

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            user = connection.execute(
                """
                SELECT role, is_active
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

            if user is None:

                raise LookupError(
                    "User account no longer exists."
                )

            if (
                user["role"] == "admin"
                and user["is_active"]
                and not is_active
            ):

                active_admins = connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM users
                    WHERE role = 'admin'
                    AND is_active = 1
                    """
                ).fetchone()["total"]

                if active_admins <= 1:

                    raise LastActiveAdministratorError()

            connection.execute(
                """
                UPDATE users

                SET is_active = ?

                WHERE id = ?
                """,
                (
                    int(is_active),
                    user_id
                ),
            )

    def delete_user(
        self,
        user_id: int
    ) -> None:

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            user = connection.execute(
                """
                SELECT role, is_active
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

            if user is None:

                raise LookupError(
                    "User account no longer exists."
                )

            if (
                user["role"] == "admin"
                and user["is_active"]
            ):

                active_admins = connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM users
                    WHERE role = 'admin'
                    AND is_active = 1
                    """
                ).fetchone()["total"]

                if active_admins <= 1:

                    raise LastActiveAdministratorError()

            connection.execute(
                """
                DELETE FROM users
                WHERE id = ?
                """,
                (user_id,),
            )