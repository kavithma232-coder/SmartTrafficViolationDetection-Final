import os
import sqlite3
import tempfile
import unittest

from auth import AuthStore, LastActiveAdministratorError


class AuthStoreRoleTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(
            self.temp_directory.name, "users.db"
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def create_legacy_database(self):
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                """
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK (is_active IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.executemany(
                """
                INSERT INTO users (
                    username, display_name, password_hash, role
                )
                VALUES (?, ?, ?, ?)
                """,
                [
                    ("admin@example.test", "Admin", "hash", "admin"),
                    ("legacy-user", "Legacy", "hash", "user"),
                ],
            )
            connection.commit()
        finally:
            connection.close()

    def test_migrates_legacy_users_to_disabled_supervisors(self):
        self.create_legacy_database()
        store = AuthStore(self.database_path)

        admin = store.get_user_by_login("admin@example.test")
        legacy_user = store.get_user_by_login("legacy-user")

        self.assertEqual(admin["role"], "admin")
        self.assertEqual(admin["email"], "admin@example.test")
        self.assertEqual(legacy_user["role"], "supervisor")
        self.assertEqual(legacy_user["is_active"], 0)
        self.assertIsNone(legacy_user["email"])

    def test_cannot_delete_the_last_active_administrator(self):
        store = AuthStore(self.database_path)
        self.assertTrue(
            store.create_first_admin(
                "admin@example.test", "Admin", "hash"
            )
        )
        admin = store.get_user_by_login("admin@example.test")

        with self.assertRaises(LastActiveAdministratorError):
            store.delete_user(admin["id"])

        store.create_user(
            "second-admin@example.test",
            "Second Admin",
            "hash",
            "admin",
        )
        store.delete_user(admin["id"])
        self.assertIsNone(store.get_user_by_login("admin@example.test"))


if __name__ == "__main__":
    unittest.main()
