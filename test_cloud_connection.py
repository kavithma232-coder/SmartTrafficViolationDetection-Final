import os
from getpass import getpass

import psycopg
import requests


def test_connection():

    database_url = getpass(
        "Enter Supabase database connection URI: "
    ).strip()

    supabase_url = input(
        "Enter Supabase project URL: "
    ).strip().rstrip("/")

    secret_key = getpass(
        "Enter Supabase secret key: "
    ).strip()

    # Test PostgreSQL connection

    try:

        with psycopg.connect(
            database_url,
            sslmode="require",
            connect_timeout=15
        ) as connection:

            with connection.cursor() as cursor:

                cursor.execute("SELECT 1")

                result = cursor.fetchone()

                if result[0] == 1:

                    print(
                        "PostgreSQL connection successful"
                    )

    except Exception as error:

        print(
            "PostgreSQL connection failed:",
            type(error).__name__
        )

        return

    # Test Supabase Storage connection

    try:

        response = requests.get(
            f"{supabase_url}/storage/v1/bucket/evidence-images",
            headers={
                "apikey": secret_key
            },
            timeout=30
        )

        if response.status_code == 200:

            print(
                "Supabase Storage connection successful"
            )

            bucket = response.json()

            print("Bucket:", bucket.get("name"))
            print("Public bucket:", bucket.get("public"))

        else:

            print(
                "Storage connection failed:",
                response.status_code
            )

            return

    except requests.RequestException:

        print("Storage connection failed")

        return

    print("All cloud connection tests passed")


if __name__ == "__main__":

    test_connection()