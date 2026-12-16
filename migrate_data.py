import os
import sqlite3
from pathlib import Path
from getpass import getpass
from contextlib import closing

import psycopg

from database import Database
from auth import AuthStore
from storage import EvidenceStorage


BASE_DIR = Path(__file__).resolve().parent

USERS_DB = BASE_DIR / "database" / "users.db"

VIOLATIONS_DB = BASE_DIR / "database" / "violations.db"

IMAGE_FOLDER = BASE_DIR / "images"

IMAGE_LIMIT = 100


def migrate():

    print("=" * 50)
    print("SMART TRAFFIC DATA MIGRATION")
    print("=" * 50)

    # Check original database files

    if not USERS_DB.is_file():

        raise RuntimeError("Local users.db is missing.")

    if not VIOLATIONS_DB.is_file():

        raise RuntimeError("Local violations.db is missing.")

    # Read existing user accounts without modifying SQLite

    with closing(sqlite3.connect(
        USERS_DB.as_uri() + "?mode=ro",
        uri=True
    )) as connection:

        users = connection.execute("""
            SELECT
                id,
                username,
                email,
                display_name,
                password_hash,
                role,
                is_active,
                created_at
            FROM users
            ORDER BY id
        """).fetchall()

    # Read existing violation records

    with closing(sqlite3.connect(
        VIOLATIONS_DB.as_uri() + "?mode=ro",
        uri=True
    )) as connection:

        violations = connection.execute("""
            SELECT
                id,
                vehicle_id,
                violation_type,
                timestamp,
                image_path,
                processing_batch_id
            FROM violations
            ORDER BY id
        """).fetchall()
    # Convert SQLite binary vehicle IDs to integers

    def normalize_vehicle_id(value):

        if value is None:
            return None

        if isinstance(value, (bytes, bytearray, memoryview)):

            raw = bytes(value)

            if len(raw) not in (1, 2, 4, 8):
                raise ValueError("Unexpected vehicle ID format")

            value = int.from_bytes(
                raw,
                byteorder="little",
                signed=True
            )

        value = int(value)

        if not -2147483648 <= value <= 2147483647:
            raise ValueError("Vehicle ID exceeds PostgreSQL integer range")

        return value

    converted_violations = []

    for record in violations:

        converted_record = (
            record[0],
            normalize_vehicle_id(record[1]),
            record[2],
            record[3],
            record[4],
            record[5]
        )

        converted_violations.append(converted_record)

    violations = converted_violations

    print("Vehicle ID conversion completed successfully")

    print("Local user accounts:", len(users))
    print("Local violation records:", len(violations))

    if not any(
        user[5] == "admin" and user[6] == 1
        for user in users
    ):

        raise RuntimeError(
            "No active administrator found."
        )

    # Select the 100 most recent available images

    selected_images = {}

    for violation in reversed(violations):

        if not violation[4]:

            continue

        filename = os.path.basename(
            violation[4].replace("\\", "/")
        )

        image_path = IMAGE_FOLDER / filename

        if image_path.is_file():

            selected_images[filename] = image_path

        if len(selected_images) >= IMAGE_LIMIT:

            break

    print("Evidence images selected:", len(selected_images))

    if len(selected_images) < IMAGE_LIMIT:

        raise RuntimeError(
            "Fewer than 100 evidence images were found."
        )

    # Request cloud credentials securely

    os.environ["DATABASE_URL"] = getpass(
        "Enter Supabase database connection URI: "
    ).strip()

    os.environ["SUPABASE_URL"] = input(
        "Enter Supabase project URL: "
    ).strip().rstrip("/")

    os.environ["SUPABASE_SECRET_KEY"] = getpass(
        "Enter Supabase secret key: "
    ).strip()

    os.environ["SUPABASE_BUCKET"] = "evidence-images"

    # Confirm migration

    confirmation = input(
        "Type MIGRATE to start the migration: "
    ).strip()

    if confirmation != "MIGRATE":

        print("Migration cancelled.")

        return

    # Create cloud database tables

    database = Database()

    auth_store = AuthStore()

    storage = EvidenceStorage()

    if not database.use_postgres:

        raise RuntimeError(
            "PostgreSQL is not enabled."
        )

    if not auth_store.use_postgres:

        raise RuntimeError(
            "Cloud authentication database is not enabled."
        )

    if not storage.enabled:

        raise RuntimeError(
            "Cloud storage is not enabled."
        )

    print("Cloud database tables initialized.")

    # Migrate database records

    with psycopg.connect(
        os.environ["DATABASE_URL"],
        sslmode="require",
        connect_timeout=15
    ) as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                ALTER TABLE public.users
                ENABLE ROW LEVEL SECURITY
            """)

            cursor.execute("""
                ALTER TABLE public.violations
                ENABLE ROW LEVEL SECURITY
            """)

            cursor.execute("""
                LOCK TABLE public.users,
                public.violations
                IN SHARE ROW EXCLUSIVE MODE
            """)

            cursor.execute("""
                SELECT COUNT(*) FROM public.users
            """)

            existing_users = cursor.fetchone()[0]

            cursor.execute("""
                SELECT COUNT(*) FROM public.violations
            """)

            existing_violations = cursor.fetchone()[0]

            if existing_users or existing_violations:

                # Allow a retry only if existing records
                # exactly match the local source.

                cursor.execute("""
                    SELECT id, username, email,
                           display_name, password_hash,
                           role, is_active, created_at
                    FROM public.users
                    ORDER BY id
                """)

                cloud_users = cursor.fetchall()

                cursor.execute("""
                    SELECT id, vehicle_id,
                           violation_type, timestamp,
                           image_path, processing_batch_id
                    FROM public.violations
                    ORDER BY id
                """)

                cloud_violations = cursor.fetchall()

                if (
                    cloud_users != users
                    or cloud_violations != violations
                ):

                    raise RuntimeError(
                        "Cloud database contains different "
                        "records. Migration stopped to "
                        "prevent overwriting data."
                    )

                print(
                    "Database records already migrated."
                )

            else:

                # Transfer original user accounts

                cursor.executemany("""
                    INSERT INTO public.users (
                        id,
                        username,
                        email,
                        display_name,
                        password_hash,
                        role,
                        is_active,
                        created_at
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s
                    )
                """, users)

                # Transfer original violation records

                cursor.executemany("""
                    INSERT INTO public.violations (
                        id,
                        vehicle_id,
                        violation_type,
                        timestamp,
                        image_path,
                        processing_batch_id
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s
                    )
                """, violations)

                # Reset automatic ID sequences

                cursor.execute("""
                    SELECT setval(
                        pg_get_serial_sequence(
                            'public.users', 'id'
                        ),
                        (SELECT MAX(id) FROM public.users)
                    )
                """)

                cursor.execute("""
                    SELECT setval(
                        pg_get_serial_sequence(
                            'public.violations', 'id'
                        ),
                        (
                            SELECT MAX(id)
                            FROM public.violations
                        )
                    )
                """)

            # Verify database counts

            cursor.execute("""
                SELECT COUNT(*) FROM public.users
            """)

            cloud_user_count = cursor.fetchone()[0]

            cursor.execute("""
                SELECT COUNT(*) FROM public.violations
            """)

            cloud_violation_count = cursor.fetchone()[0]

            if (
                cloud_user_count != len(users)
                or cloud_violation_count != len(violations)
            ):

                raise RuntimeError(
                    "Database verification failed."
                )

    print("User accounts migrated:", cloud_user_count)

    print(
        "Violation records migrated:",
        cloud_violation_count
    )

    # Upload evidence images

    uploaded = 0

    failed = 0

    for filename, image_path in selected_images.items():

        try:

            try:

                storage.upload_image(
                    str(image_path),
                    filename
                )

            except Exception:

                # If the image already exists,
                # verify it instead of overwriting it.

                existing = storage.download_image(
                    filename
                )

                if existing != image_path.read_bytes():

                    raise RuntimeError(
                        "Image upload or verification failed."
                    )

            # Verify uploaded image

            downloaded = storage.download_image(
                filename
            )

            if downloaded != image_path.read_bytes():

                raise RuntimeError(
                    "Image verification failed."
                )

            uploaded += 1

            print(
                f"Image verified: "
                f"{uploaded}/{len(selected_images)}"
            )

        except Exception as error:

            failed += 1

            print(
                f"Image failed: {filename} "
                f"({type(error).__name__})"
            )

    # Final migration report

    print("=" * 50)

    print("MIGRATION RESULTS")

    print("=" * 50)

    print("Cloud user accounts:", cloud_user_count)

    print(
        "Cloud violation records:",
        cloud_violation_count
    )

    print("Evidence images verified:", uploaded)

    print("Failed images:", failed)

    print("Original local data preserved.")

    if failed == 0:

        print("MIGRATION COMPLETED SUCCESSFULLY")

    else:

        print(
            "DATABASE MIGRATION COMPLETED, "
            "BUT SOME IMAGES REQUIRE RETRYING."
        )


if __name__ == "__main__":

    try:

        migrate()

    except psycopg.Error as error:

        print("Migration stopped:", type(error).__name__)

        print("Error message:", error.diag.message_primary)

        print("Error hint:", error.diag.message_hint)

        print("Column:", error.diag.column_name)

        print("SQLSTATE:", error.sqlstate)

        print("Original local files have not been deleted.")

    except Exception as error:

        print("Migration stopped:", type(error).__name__)

        print("Original local files have not been deleted.")