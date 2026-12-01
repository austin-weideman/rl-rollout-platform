"""Tool server that runs inside the sandbox and speaks JSON lines over stdin and stdout.

Requests:  {"operation": "schemas"}  |  {"operation": "call", "sequence_number": 1, "tool": "get_ticket", "args": {...}}
Responses: {"ok": true, "result": ...}  |  {"ok": false, "error": {"kind": ..., "message": ...}}
A response with "server_fault": true means the server itself broke, not the agent.
"""

import argparse
import json
import sqlite3
import sys
import traceback

from .app import Helpdesk, ToolError
from .tools import TOOLS, call_tool


def handle(helpdesk: Helpdesk, request: dict, results_by_sequence_number: dict[int, dict]) -> dict:
    operation = request.get("operation")
    if operation == "schemas":
        return {"ok": True, "result": [t.schema() for t in TOOLS]}
    if operation != "call":
        return {"ok": False, "server_fault": True, "error": {"kind": "bad_request", "message": f"unknown operation {operation}"}}
    sequence_number = request["sequence_number"]
    if sequence_number in results_by_sequence_number:
        return results_by_sequence_number[sequence_number]
    try:
        response = {"ok": True, "result": call_tool(helpdesk, request["tool"], request.get("args") or {})}
    except ToolError as e:
        response = {"ok": False, "error": {"kind": e.kind, "message": e.message}}
    results_by_sequence_number[sequence_number] = response
    return response


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True, help="The helpdesk SQLite database file")
    args = parser.parse_args()
    helpdesk = Helpdesk(sqlite3.connect(args.state))
    results_by_sequence_number: dict[int, dict] = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            response = handle(helpdesk, json.loads(line), results_by_sequence_number)
        except Exception:
            response = {"ok": False, "server_fault": True, "error": {"kind": "internal", "message": traceback.format_exc()}}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()
    helpdesk.connection.close()


if __name__ == "__main__":
    main()
