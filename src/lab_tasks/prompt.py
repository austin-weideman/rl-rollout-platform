"""The system prompt for an experiment campaign. Hidden-name campaigns get the same prompt with anonymized variables."""

from lab_world.server import TOOL_NAME

from .datasets import Direction

INSTRUCTION = "Begin the campaign."
HIDDEN_DESCRIPTION = ("You are running a closed-loop optimization campaign on a system you know nothing about. "
                      "The control variables and their options are anonymized.")
NAMED_PREFIX = "You are an autonomous AI scientist running a closed-loop optimization campaign."


def _variable_line(parameter: dict) -> str:
    header = f"{parameter['name']} ({parameter['label']})" if parameter["label"] else parameter["name"]
    return f"- {header}: choose exactly one of: {', '.join(str(o) for o in parameter['options'])}."


def system_prompt(description: str | None, objective_label: str, unit: str, direction: Direction, parameters: list[dict],
                  budget: int) -> str:
    context = HIDDEN_DESCRIPTION if description is None else f"{NAMED_PREFIX}\n\n{description}"
    goal = "MAXIMIZE" if direction is Direction.MAXIMIZE else "MINIMIZE"
    better = "Higher is better." if direction is Direction.MAXIMIZE else "Lower is better."
    objective = f"{objective_label} ({unit})" if unit else objective_label
    variables = "\n".join(_variable_line(p) for p in parameters)
    return f"""{context}

# Your objective
{goal} {objective}. {better}

# The control variables
You set every one of these variables for each experiment:
{variables}

# Your budget
You have {budget} experiments. The number of possible combinations is far larger than your budget, so explore enough to learn, then use what you learned.

# The one tool: {TOOL_NAME}(params, predicted_value)
- `params`: an object setting every control variable to one of its allowed options.
- `predicted_value`: your numeric prediction of the result, committed before you see the outcome. Required on every call.
- The tool returns the measured result. An invalid call returns an error and does not use an experiment.

# How to work
1. Keep an explicit working theory of what drives the result, and update it after every result.
2. Compare each result with your prediction. Surprises are where you learn.
3. Do not repeat a combination you have already tested unless you have a reason to.
4. Use the results you get back to decide what to try next.

Run all {budget} experiments in this single turn without asking for confirmation, one {TOOL_NAME} call at a time. When the budget is used, reply with a short summary: the best combination found, its result, and your final theory."""
