"""Part E1: one extraction contract, used both to write the prompt and to check the reply.

There is exactly one definition of the keys, types and allowed values (CONTRACT); build_prompt serialises it
and check() reads it. Nothing here repairs a malformed reply.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Drop shouting punctuation and collapse whitespace: fewer characters, same meaning."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the serialised contract, optional feedback, and last the MESSAGE line."""
    lines = ["Write only valid JSON following this contract.",
             "CONTRACT: " + json.dumps(CONTRACT, sort_keys=False)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)          # must stay the last line: the model reads everything after it
    return "\n".join(lines)


def parse(raw):
    """Strict: the reply must be a JSON object and nothing else (a code fence is a failure)."""
    obj = json.loads(raw)                      # raises json.JSONDecodeError, a subclass of ValueError
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)   # a boolean is not a number
    return False


def check(result):
    """Return a list of problems (empty list = the reply honours the contract)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s, got %r" % (key, rule["type"], value))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s, got %r" % (key, rule["allowed"], value))
    for key in result:
        if key not in CONTRACT:
            problems.append("unexpected key %s" % key)
    return problems
