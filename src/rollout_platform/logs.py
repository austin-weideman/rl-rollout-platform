"""Structured logs: one JSON object per line, with named fields, on stdout."""

import json
import sys
from datetime import UTC, datetime


def log(event: str, **fields) -> None:
    record = {"time": datetime.now(UTC).isoformat(timespec="milliseconds"), "event": event, **fields}
    sys.stdout.write(json.dumps(record, default=str) + "\n")
    sys.stdout.flush()
