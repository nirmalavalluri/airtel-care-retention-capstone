"""Part A, Task 4: a small record validator. It reports problems and never normalises a value."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(value):
    return value is None or str(value).strip() in MISSING_TOKENS


def safe_int(value):
    """int(value) or None; accepts '30' and '30.0', never raises."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f != int(f):          # NaN or a fraction is not an int
        return None
    return int(f)


def safe_float(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def validate_record(record, schema=SCHEMA):
    """Return a list of (field, rule) pairs that the record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue                                   # a missing value stops further checks
        if rules["type"] == "int":
            value = safe_int(value)
        elif rules["type"] == "float":
            value = safe_float(value)
        else:
            value = str(value)
        if value is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
