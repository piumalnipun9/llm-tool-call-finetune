"""Five toy tools with made-up data, so the model must call them instead of answering from memory.

Each tool returns a JSON-serialisable dict; unknown inputs return {"error": ...}.
TOOLS holds the JSON schemas that go into the chat template.
"""
from __future__ import annotations

import ast
import hashlib
import math
import operator

# ---------------------------------------------------------------- fake data
CITIES = ["Paris", "Lisbon", "Nairobi", "Oslo", "Lima", "Hanoi", "Toronto", "Cairo", "Perth", "Quito",
          "Dublin", "Seoul", "Accra", "Prague", "Denver", "Mumbai", "Havana", "Tbilisi", "Kandy", "Bergen",
          "Galle", "Porto", "Zurich", "Austin"]
CONDITIONS = ["sunny", "cloudy", "rainy", "windy", "foggy", "snowy", "stormy", "partly cloudy"]

CATALOG = {  # fictional products -> price in USD
    "nimbus backpack": 54.99, "orbit headphones": 129.0, "zento desk lamp": 38.5, "kiro water bottle": 17.25,
    "lumo smart bulb": 12.8, "trekka hiking boots": 149.95, "pico coffee grinder": 64.0, "vela yoga mat": 29.9,
    "aero drone mini": 219.0, "quill fountain pen": 45.5, "solis power bank": 33.75, "mira wall clock": 24.0,
    "bolt e-scooter": 499.0, "fern plant pot": 9.6, "echo bluetooth speaker": 79.99, "tundra wool scarf": 22.4,
    "pixel sketchbook": 14.2, "rally tennis racket": 89.5, "drift skateboard": 74.0, "halo ring light": 41.3,
}

EVENTS = {  # fictional calendar, year 2026
    "2026-12-01": ["Dentist appointment at 09:00"],
    "2026-12-02": ["Team stand-up at 10:00", "Lunch with Amal at 12:30"],
    "2026-12-03": ["Project review at 14:00"],
    "2026-12-04": [],
    "2026-12-05": ["Yoga class at 07:30", "Movie night at 20:00"],
    "2026-12-07": ["Budget meeting at 11:00"],
    "2026-12-08": ["Call with supplier at 16:00"],
    "2026-12-09": [],
    "2026-12-10": ["Guitar lesson at 18:00"],
    "2026-12-11": ["Board meeting at 09:30", "Flight to Colombo at 22:15"],
    "2026-12-14": ["Car service at 08:00"],
    "2026-12-15": ["Thesis submission deadline"],
    "2026-12-16": ["Coffee with Nimal at 15:00"],
    "2026-12-18": ["Office party at 19:00"],
    "2026-12-21": ["Doctor check-up at 10:15", "Gym at 18:30"],
    "2026-12-22": [],
    "2026-12-24": ["Family dinner at 19:30"],
    "2026-12-28": ["Hackathon kickoff at 09:00"],
}

UNITS = {  # (from, to) -> function
    ("km", "mi"): lambda v: v * 0.621371, ("mi", "km"): lambda v: v / 0.621371,
    ("kg", "lb"): lambda v: v * 2.20462, ("lb", "kg"): lambda v: v / 2.20462,
    ("m", "ft"): lambda v: v * 3.28084, ("ft", "m"): lambda v: v / 3.28084,
    ("L", "gal"): lambda v: v * 0.264172, ("gal", "L"): lambda v: v / 0.264172,
    ("C", "F"): lambda v: v * 9 / 5 + 32, ("F", "C"): lambda v: (v - 32) * 5 / 9,
}
UNIT_NAMES = ["km", "mi", "kg", "lb", "m", "ft", "L", "gal", "C", "F"]


def _h(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest(), 16)


# ---------------------------------------------------------------- tools
def get_weather(city: str, day: str = "today") -> dict:
    c = next((x for x in CITIES if x.lower() == str(city).strip().lower()), None)
    if c is None:
        return {"error": f"unknown city '{city}'"}
    day = str(day).strip().lower()
    if day not in ("today", "tomorrow"):
        return {"error": "day must be 'today' or 'tomorrow'"}
    h = _h(c, day)
    return {"city": c, "day": day, "condition": CONDITIONS[h % len(CONDITIONS)], "temp_c": (h >> 8) % 36 - 3}


def get_price(item: str) -> dict:
    key = str(item).strip().lower()
    if key not in CATALOG:
        return {"error": f"item '{item}' not found"}
    return {"item": key, "price_usd": CATALOG[key]}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sqrt" and len(node.args) == 1:
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("unsupported expression")


def safe_eval(expr: str) -> float:
    return _eval(ast.parse(str(expr).replace("^", "**").replace("×", "*"), mode="eval"))


def calculator(expression: str) -> dict:
    try:
        v = safe_eval(expression)
    except Exception:
        return {"error": f"cannot evaluate '{expression}'"}
    return {"expression": expression, "result": round(v, 4)}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    try:
        v = float(value)
    except Exception:
        return {"error": "value must be a number"}
    f = UNITS.get((str(from_unit), str(to_unit)))
    if f is None:
        return {"error": f"cannot convert {from_unit} to {to_unit}"}
    return {"value": v, "from_unit": from_unit, "to_unit": to_unit, "result": round(f(v), 2)}


def get_events(date: str) -> dict:
    d = str(date).strip()
    if not (len(d) == 10 and d.startswith("2026-")):
        return {"error": "date must be YYYY-MM-DD in 2026"}
    return {"date": d, "events": EVENTS.get(d, [])}


FUNCTIONS = {"get_weather": get_weather, "get_price": get_price, "calculator": calculator,
             "convert_units": convert_units, "get_events": get_events}


def call_tool(name: str, arguments: dict) -> dict:
    if name not in FUNCTIONS:
        return {"error": f"unknown tool '{name}'"}
    try:
        return FUNCTIONS[name](**arguments)
    except TypeError as e:
        return {"error": f"bad arguments: {e}"}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


TOOLS = [
    _fn("get_weather", "Current weather for a city (temperature in Celsius).",
        {"city": {"type": "string", "description": "City name"},
         "day": {"type": "string", "enum": ["today", "tomorrow"]}}, ["city"]),
    _fn("get_price", "Price in USD of a product in our store catalog.",
        {"item": {"type": "string", "description": "Product name"}}, ["item"]),
    _fn("calculator", "Evaluate an arithmetic expression, e.g. '3 * (4 + 5)'.",
        {"expression": {"type": "string"}}, ["expression"]),
    _fn("convert_units", "Convert a value between units.",
        {"value": {"type": "number"},
         "from_unit": {"type": "string", "enum": UNIT_NAMES},
         "to_unit": {"type": "string", "enum": UNIT_NAMES}}, ["value", "from_unit", "to_unit"]),
    _fn("get_events", "The user's calendar events on a date.",
        {"date": {"type": "string", "description": "Date as YYYY-MM-DD (year 2026)"}}, ["date"]),
]
