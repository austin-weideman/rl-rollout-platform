"""Verifier entrypoint. Reads the answer key and the exported database, prints one JSON grade.

Exit code 0 means graded. Exit code 2 means the inputs could not be graded, which is an infrastructure failure.
"""

import argparse
import json
import os
import sqlite3
import stat
import sys

from .grade import grade
from .projection import project_file

MAX_DATABASE_BYTES = 50 * 1024 * 1024
SQLITE_HEADER = b"SQLite format 3\x00"


class UngradableInput(Exception):
    pass


def check_exported_database(path: str) -> None:
    file_status = os.lstat(path)
    if not stat.S_ISREG(file_status.st_mode):
        raise UngradableInput(f"{path} is not a regular file")
    if file_status.st_mode & (stat.S_ISUID | stat.S_ISGID):
        raise UngradableInput(f"{path} has setuid or setgid bits")
    if file_status.st_size > MAX_DATABASE_BYTES:
        raise UngradableInput(f"{path} is larger than {MAX_DATABASE_BYTES} bytes")
    with open(path, "rb") as f:
        if f.read(len(SQLITE_HEADER)) != SQLITE_HEADER:
            raise UngradableInput(f"{path} is not a SQLite database")
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise UngradableInput(f"{path} failed the SQLite integrity check")
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-key", required=True)
    parser.add_argument("--final-state", required=True, help="The exported helpdesk SQLite database file")
    parser.add_argument("--naive", action="store_true", help="Skip the unexpected-changes check")
    args = parser.parse_args()
    try:
        check_exported_database(args.final_state)
        with open(args.answer_key) as f:
            answer_key = json.load(f)
        result = grade(answer_key, project_file(args.final_state), check_unexpected_changes=not args.naive)
    except UngradableInput as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
