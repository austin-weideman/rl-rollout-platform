"""Verifier entrypoint. Reads the answer key and the exported campaign state, prints one JSON grade.

Exit code 0 means graded. Exit code 2 means the inputs could not be graded, which is an infrastructure failure.
"""

import argparse
import json
import os
import stat
import sys

from .grade import grade

MAX_STATE_BYTES = 50 * 1024 * 1024


class UngradableInput(Exception):
    pass


def read_experiments(path: str, answer_key: dict) -> list[dict]:
    file_status = os.lstat(path)
    if not stat.S_ISREG(file_status.st_mode):
        raise UngradableInput(f"{path} is not a regular file")
    if file_status.st_size > MAX_STATE_BYTES:
        raise UngradableInput(f"{path} is larger than {MAX_STATE_BYTES} bytes")
    try:
        with open(path) as f:
            experiments = json.load(f)["experiments"]
    except (ValueError, KeyError, TypeError) as e:
        raise UngradableInput(f"{path} is not a campaign state file: {type(e).__name__}") from e
    if not isinstance(experiments, list) or len(experiments) > answer_key["budget"]:
        raise UngradableInput(f"{path} holds more experiments than the budget of {answer_key['budget']}")
    for experiment in experiments:
        if not isinstance(experiment, dict) or experiment.get("key") not in answer_key["scores"]:
            raise UngradableInput(f"{path} holds an experiment that is not a recipe of this task")
        if isinstance(experiment.get("predicted"), bool) or not isinstance(experiment.get("predicted"), (int, float)):
            raise UngradableInput(f"{path} holds an experiment without a numeric prediction")
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-key", required=True)
    parser.add_argument("--final-state", required=True, help="The exported campaign state JSON file")
    args = parser.parse_args()
    with open(args.answer_key) as f:
        answer_key = json.load(f)
    try:
        result = grade(answer_key, read_experiments(args.final_state, answer_key))
    except UngradableInput as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
