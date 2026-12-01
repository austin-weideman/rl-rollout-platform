"""Tool server for one experiment campaign. Runs inside the sandbox and speaks JSON lines over stdin and stdout.

Requests:  {"operation": "schemas"}  |  {"operation": "call", "sequence_number": 1, "tool": "run_experiment", "args": {...}}
Responses: {"ok": true, "result": ...}  |  {"ok": false, "error": {"kind": ..., "message": ...}}
A response with "server_fault": true means the server itself broke, not the agent.

The state file holds the campaign's budget, the variables as presented to the agent, the value to show for each recipe,
and the log of experiments run so far. It is rewritten after every experiment and exported when the agent stops.
"""

import argparse
import json
import os
import random
import sys
import traceback

TOOL_NAME = "run_experiment"


class ToolError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def recipe_key(indices: list[int]) -> str:
    return ",".join(str(i) for i in indices)


def schema(state: dict) -> dict:
    properties = {p["name"]: {"enum": p["options"]} for p in state["parameters"]}
    return {
        "name": TOOL_NAME,
        "description": "Run one experiment and return its measured result. Uses one experiment from the budget.",
        "parameters": {
            "type": "object",
            "properties": {
                "params": {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False},
                "predicted_value": {"type": "number", "description": "Your prediction of the result, committed before you see it."},
            },
            "required": ["params", "predicted_value"],
            "additionalProperties": False,
        },
    }


def _option_index(parameter: dict, value) -> int:
    for index, option in enumerate(parameter["options"]):
        if option == value or str(option) == str(value):
            return index
    raise ToolError("invalid_params", f"{parameter['name']} must be one of {parameter['options']}, not {value!r}")


def run_experiment(state: dict, args: dict) -> dict:
    params, predicted = args.get("params"), args.get("predicted_value")
    names = [p["name"] for p in state["parameters"]]
    if not isinstance(params, dict) or set(params) != set(names):
        raise ToolError("invalid_params", f"params must set exactly these variables: {names}")
    if isinstance(predicted, bool) or not isinstance(predicted, (int, float)):
        raise ToolError("invalid_params", "predicted_value must be a number")
    indices = [_option_index(p, params[p["name"]]) for p in state["parameters"]]
    used = len(state["experiments"])
    if used >= state["budget"]:
        raise ToolError("budget_exhausted", f"all {state['budget']} experiments are used")
    key = recipe_key(indices)
    if key not in state["shown"]:
        raise ToolError("invalid_params", "this combination cannot be run")
    values = state["shown"][key]
    measured = random.Random(f"{state['noise_seed']}:{used}").choice(values)
    state["experiments"].append({"key": key, "params": params, "measured": measured, "predicted": predicted})
    return {"measured": measured, "experiments_used": used + 1, "experiments_left": state["budget"] - used - 1}


def save(state: dict, path: str) -> None:
    temporary = path + ".writing"
    with open(temporary, "w") as f:
        json.dump(state, f)
    os.replace(temporary, path)


def handle(state: dict, path: str, request: dict, results_by_sequence_number: dict[int, dict]) -> dict:
    operation = request.get("operation")
    if operation == "schemas":
        return {"ok": True, "result": [schema(state)]}
    if operation != "call":
        return {"ok": False, "server_fault": True, "error": {"kind": "bad_request", "message": f"unknown operation {operation}"}}
    sequence_number = request["sequence_number"]
    if sequence_number in results_by_sequence_number:
        return results_by_sequence_number[sequence_number]
    try:
        if request["tool"] != TOOL_NAME:
            raise ToolError("unknown_tool", f"the only tool is {TOOL_NAME}")
        response = {"ok": True, "result": run_experiment(state, request.get("args") or {})}
        save(state, path)
    except ToolError as e:
        response = {"ok": False, "error": {"kind": e.kind, "message": e.message}}
    results_by_sequence_number[sequence_number] = response
    return response


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True, help="The campaign state JSON file")
    args = parser.parse_args()
    with open(args.state) as f:
        state = json.load(f)
    results_by_sequence_number: dict[int, dict] = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            response = handle(state, args.state, json.loads(line), results_by_sequence_number)
        except Exception:
            response = {"ok": False, "server_fault": True, "error": {"kind": "internal", "message": traceback.format_exc()}}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
