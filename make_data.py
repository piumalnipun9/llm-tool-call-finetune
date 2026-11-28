"""Template-generated tool-calling dataset.

  python make_data.py --out data --train 1200 --test 100 --seed 42

Every example is a full conversation (user -> [assistant tool call -> tool result]* -> assistant answer)
plus what the evaluation needs: the expected calls and a check for the final answer.
The test set uses *different phrasing templates* from training, and half of its cities/products
never appear in training.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tools import CATALOG, CITIES, EVENTS, call_tool

MONTH = "December"
ORD = {1: "1st", 2: "2nd", 3: "3rd", 21: "21st", 22: "22nd", 23: "23rd", 31: "31st"}


def ordinal(d):
    return ORD.get(d, f"{d}th")


def tc(name, args):
    """Assistant tool-call text in Qwen2.5's (Hermes) format."""
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def num(x):
    return f"{x:g}" if float(x) != int(x) else str(int(x))


# ------------------------------------------------------------------ phrasing pools (train | test)
P = {
    "weather": (
        ["What's the weather in {city} {day}?", "How is the weather in {city} {day}?",
         "Tell me the weather for {city} {day}.", "weather {city} {day}", "Is it hot in {city} {day}?",
         "What will the weather be like in {city} {day}?", "Give me the forecast for {city} {day}."],
        ["I'm heading to {city} — what conditions should I expect {day}?",
         "Could you check how warm it is in {city} {day}?", "Any idea what the sky looks like over {city} {day}?",
         "{city} {day}: temperature and conditions please"]),
    "price": (
        ["How much is the {item}?", "What does the {item} cost?", "Price of the {item}?",
         "Can you look up the price of the {item}?", "How much do you charge for the {item}?"],
        ["I'm thinking about buying the {item}. What would it set me back?",
         "Quick check: the {item}, what's it going for in your store?", "{item} — cost?"]),
    "calc": (
        ["What is {expr}?", "Calculate {expr}.", "Compute {expr} for me.", "{expr} = ?",
         "Can you work out {expr}?"],
        ["I need the result of {expr}, please.", "Help me evaluate this: {expr}",
         "What do you get if you do {expr}?"]),
    "convert": (
        ["Convert {v} {fu} to {tu}.", "How many {tu} is {v} {fu}?", "What is {v} {fu} in {tu}?",
         "{v} {fu} to {tu}", "Change {v} {fu} into {tu}."],
        ["My recipe says {v} {fu}; how much is that in {tu}?",
         "If something measures {v} {fu}, what is it in {tu}?", "Express {v} {fu} as {tu}, please."]),
    "events": (
        ["What's on my calendar on {date}?", "Do I have anything scheduled on {date}?",
         "Show my events for {date}.", "What are my plans on {date}?", "Am I busy on {date}?"],
        ["Remind me what I've got going on {date}.", "Is my schedule free on {date}?",
         "Could you pull up my agenda for {date}?"]),
    "chain_price": (
        ["How much would {q} {item}s cost?", "What's the total for {q} of the {item}?",
         "I want to buy {q} {item}s. What's the total?"],
        ["If I order {q} units of the {item}, how much do I pay altogether?",
         "Total cost for a pack of {q} {item}s?"]),
    "chain_weather": (
        ["What's the temperature in {city} {day} in Fahrenheit?",
         "How warm is it in {city} {day}, in degrees F?"],
        ["My friend in the US wants to know how hot {city} is {day} — give it in Fahrenheit.",
         "Fahrenheit reading for {city} {day}?"]),
}
UNIT_WORDS = {"km": ["km", "kilometers"], "mi": ["miles", "mi"], "kg": ["kg", "kilograms"],
              "lb": ["pounds", "lbs"], "m": ["meters", "m"], "ft": ["feet", "ft"], "L": ["liters", "litres"],
              "gal": ["gallons", "gal"], "C": ["degrees Celsius", "°C"], "F": ["degrees Fahrenheit", "°F"]}
UNIT_WORDS_TEST = {"km": ["kilometres"], "mi": ["miles"], "kg": ["kilos"], "lb": ["pounds"], "m": ["metres"],
                   "ft": ["feet"], "L": ["litres"], "gal": ["US gallons"], "C": ["Celsius"], "F": ["Fahrenheit"]}
PAIRS = [("km", "mi"), ("mi", "km"), ("kg", "lb"), ("lb", "kg"), ("m", "ft"), ("ft", "m"),
         ("L", "gal"), ("gal", "L"), ("C", "F"), ("F", "C")]
DAY_WORDS = {"today": (["today", "right now", "today"], ["at the moment", "this afternoon"]),
             "tomorrow": (["tomorrow", "tomorrow"], ["tomorrow morning", "the day after today"])}


def date_text(d, test):
    iso = f"2026-12-{d:02d}"
    if test:
        return random.choice([f"the {ordinal(d)} of {MONTH}", f"{MONTH[:3]} {d}", iso, f"{d}/12/2026"])
    return random.choice([f"{MONTH} {d}", f"{MONTH} {ordinal(d)}", f"{d} {MONTH}", iso])


# ------------------------------------------------------------------ no-tool requests
NO_TOOL_TRAIN = [
    ("What is the capital of France?", "The capital of France is Paris.", ["paris"]),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare.", ["shakespeare"]),
    ("How many days are in a week?", "There are 7 days in a week.", ["7|seven"]),
    ("What is the chemical symbol for water?", "The chemical formula for water is H2O.", ["h2o"]),
    ("Translate 'thank you' into Spanish.", "'Thank you' in Spanish is 'gracias'.", ["gracias"]),
    ("What planet is known as the Red Planet?", "Mars is known as the Red Planet.", ["mars"]),
    ("Hi there!", "Hello! How can I help you today?", []),
    ("Thanks, that's all.", "You're welcome! Have a great day.", []),
    ("Tell me a short joke.", "Why don't scientists trust atoms? Because they make up everything!", []),
    ("What does a thermometer measure?", "A thermometer measures temperature.", ["temperature"]),
    ("What is the formula to convert Celsius to Fahrenheit?",
     "To convert Celsius to Fahrenheit, multiply by 9/5 and add 32: F = C × 9/5 + 32.", ["32"]),
    ("Why is the sky blue?", "The sky looks blue because air molecules scatter short blue wavelengths of sunlight "
     "more than longer red ones (Rayleigh scattering).", ["scatter"]),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth.", ["pacific"]),
    ("Give me a synonym for 'happy'.", "A synonym for 'happy' is 'joyful'.", []),
    ("What is photosynthesis?", "Photosynthesis is how plants use sunlight, water and carbon dioxide to make "
     "glucose and release oxygen.", ["sunlight|light"]),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci.", ["leonardo|da vinci"]),
    ("Write a haiku about the sea.", "Waves fold into foam,\nsalt wind carries gull voices,\nthe tide breathes and goes.", []),
    ("What tools can you use?", "I can check the weather, look up product prices, do calculations, convert units "
     "and read your calendar.", []),
    ("How many continents are there?", "There are 7 continents.", ["7|seven"]),
    ("What language is spoken in Brazil?", "The main language spoken in Brazil is Portuguese.", ["portuguese"]),
    ("What is the boiling point of water in Celsius?", "Water boils at 100 °C at sea level.", ["100"]),
    ("Can you recommend a good habit for better sleep?", "Try keeping a consistent bedtime and avoiding screens "
     "for an hour before sleep.", []),
    ("What is an API?", "An API (application programming interface) is a defined way for programs to talk to "
     "each other.", ["interface"]),
    ("Spell 'necessary' backwards.", "'necessary' backwards is 'yrassecen'.", ["yrassecen"]),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon, "
     "in 1969.", ["armstrong"]),
    ("What is the opposite of 'ancient'?", "The opposite of 'ancient' is 'modern'.", ["modern"]),
    ("Is a tomato a fruit or a vegetable?", "Botanically, a tomato is a fruit.", ["fruit"]),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit.", ["central processing unit"]),
]
NO_TOOL_TEST = [
    ("Who discovered penicillin?", ["fleming"]),
    ("What's the capital city of Japan?", ["tokyo"]),
    ("Good morning! How are you?", []),
    ("How many legs does a spider have?", ["8|eight"]),
    ("Explain in one sentence what a kilometre is.", ["1000|thousand|1,000"]),
    ("What gas do humans breathe out?", ["carbon dioxide|co2"]),
    ("Write two lines of poetry about autumn.", []),
    ("Which is bigger, the Sun or the Moon?", ["sun"]),
    ("What is the freezing point of water in Fahrenheit?", ["32"]),
    ("What does HTML stand for?", ["hypertext markup language"]),
    ("Can you suggest a name for a pet cat?", []),
    ("In which country are the pyramids of Giza?", ["egypt"]),
    ("What is the square root of a negative number called?", ["imaginary"]),
    ("Thank you so much for the help!", []),
    ("What do bees make?", ["honey"]),
    ("How many hours are in a day?", ["24|twenty-four"]),
    ("Who developed the theory of relativity?", ["einstein"]),
    ("What colour do you get by mixing blue and yellow?", ["green"]),
    ("Why do we have seasons on Earth?", ["tilt|axis"]),
    ("Tell me a fun fact about octopuses.", []),
    ("What is the tallest mountain in the world?", ["everest"]),
    ("What's a word that rhymes with 'cat'?", []),
    ("Name a programming language that starts with P.", ["python|perl|php|pascal|prolog"]),
    ("Is the weather something you can feel? Just curious, no need to look anything up.", []),
]


# ------------------------------------------------------------------ builders
def build(kind, test, ents):
    pool = P[kind][1 if test else 0] if kind in P else None
    msgs, calls = [], []

    def run(name, args):
        calls.append({"name": name, "arguments": args})
        res = call_tool(name, args)
        msgs.append({"role": "assistant", "content": tc(name, args)})
        msgs.append({"role": "tool", "content": json.dumps(res)})
        return res

    if kind == "weather" or kind == "chain_weather":
        city, day = random.choice(ents["cities"]), random.choice(["today", "tomorrow"])
        dw = random.choice(DAY_WORDS[day][1 if test else 0])
        user = random.choice(pool).format(city=city, day=dw)
        msgs.append({"role": "user", "content": user})
        r = run("get_weather", {"city": city, "day": day})
        if kind == "weather":
            ans = random.choice([f"It's {r['condition']} in {city} {day}, at {r['temp_c']}°C.",
                                 f"{city} {day}: {r['condition']}, {r['temp_c']}°C."])
            check = {"numbers": [r["temp_c"]], "words": [r["condition"]]}
        else:
            r2 = run("convert_units", {"value": r["temp_c"], "from_unit": "C", "to_unit": "F"})
            ans = f"It's {r['condition']} in {city} {day}: {num(r2['result'])}°F ({r['temp_c']}°C)."
            check = {"numbers": [r2["result"]]}
    elif kind in ("price", "chain_price"):
        item = random.choice(ents["items"])
        if kind == "price":
            user = random.choice(pool).format(item=item.title() if random.random() < .5 else item)
            msgs.append({"role": "user", "content": user})
            r = run("get_price", {"item": item})
            ans = random.choice([f"The {item.title()} costs ${num(r['price_usd'])}.",
                                 f"It's ${num(r['price_usd'])}."])
            check = {"numbers": [r["price_usd"]]}
        else:
            q = random.randint(2, 9)
            user = random.choice(pool).format(item=item, q=q)
            msgs.append({"role": "user", "content": user})
            r = run("get_price", {"item": item})
            r2 = run("calculator", {"expression": f"{num(r['price_usd'])} * {q}"})
            ans = f"{q} × ${num(r['price_usd'])} = ${num(r2['result'])} in total."
            check = {"numbers": [r2["result"]]}
    elif kind == "calc":
        a, b, c = random.randint(12, 999), random.randint(3, 99), random.randint(2, 60)
        expr = random.choice([f"{a} * {b}", f"{a} * {b} + {c}", f"({a} + {b}) * {c}", f"{a} / {c}",
                              f"{a} - {b} * {c}", f"{b} ^ 3"])
        user = random.choice(pool).format(expr=expr)
        msgs.append({"role": "user", "content": user})
        r = run("calculator", {"expression": expr})
        ans = random.choice([f"{expr} = {num(r['result'])}.", f"The result is {num(r['result'])}."])
        check = {"numbers": [r["result"]]}
    elif kind == "convert":
        fu, tu = random.choice(PAIRS)
        v = random.choice([random.randint(1, 250), round(random.uniform(1, 100), 1)])
        words = UNIT_WORDS_TEST if test else UNIT_WORDS
        user = random.choice(pool).format(v=num(v), fu=random.choice(words[fu]), tu=random.choice(words[tu]))
        msgs.append({"role": "user", "content": user})
        r = run("convert_units", {"value": v, "from_unit": fu, "to_unit": tu})
        ans = f"{num(v)} {fu} is {num(r['result'])} {tu}."
        check = {"numbers": [r["result"]]}
    elif kind == "events":
        d = random.choice(ents["days"])
        user = random.choice(pool).format(date=date_text(d, test))
        msgs.append({"role": "user", "content": user})
        r = run("get_events", {"date": f"2026-12-{d:02d}"})
        if r["events"]:
            ans = f"On {MONTH} {d} you have: " + "; ".join(r["events"]) + "."
            check = {"words": [e.split(" at ")[0].lower() for e in r["events"]]}
        else:
            ans = f"You have nothing scheduled on {MONTH} {d}."
            check = {"any_words": ["nothing", "no events", "free", "no scheduled", "not have any", "don't have any",
                                   "no plans", "empty"]}
    elif kind == "none":
        if test:
            user, kws = ents["none_test"].pop()
            ans = None
        else:
            user, ans, kws = random.choice(NO_TOOL_TRAIN)
        msgs.append({"role": "user", "content": user})
        check = {"alts": kws}
    else:
        raise ValueError(kind)
    if ans is not None:
        msgs.append({"role": "assistant", "content": ans})
    return {"type": kind, "user": msgs[0]["content"], "messages": msgs, "expected_calls": calls, "check": check}


MIX_TRAIN = {"weather": .15, "price": .12, "calc": .12, "convert": .14, "events": .12,
             "chain_price": .08, "chain_weather": .07, "none": .20}
MIX_TEST = {"weather": 12, "price": 10, "calc": 12, "convert": 12, "events": 12,
            "chain_price": 10, "chain_weather": 8, "none": 24}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    items = sorted(CATALOG)
    random.shuffle(items)
    cities = CITIES[:]
    random.shuffle(cities)
    days = sorted(int(k[-2:]) for k in EVENTS) + [6, 12, 19, 27]  # some dates with no entry at all
    train_ents = {"cities": cities[:16], "items": items[:14], "days": days}
    test_ents = {"cities": cities[8:], "items": items[7:], "days": days,  # half of these are unseen in training
                 "none_test": list(reversed(NO_TOOL_TEST))}

    train = []
    for kind, frac in MIX_TRAIN.items():
        train += [build(kind, False, train_ents) for _ in range(round(frac * a.train))]
    random.shuffle(train)
    test = []
    for kind, n in MIX_TEST.items():
        test += [build(kind, True, test_ents) for _ in range(n)]
    seen_users = {x["user"] for x in train}
    for i, x in enumerate(train):
        x["id"] = f"train{i:04d}"
    for i, x in enumerate(test):
        x["id"] = f"test{i:03d}"
    for name, rows in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    overlap = sum(x["user"] in seen_users for x in test)
    counts = lambda rows: {k: sum(r["type"] == k for r in rows) for k in MIX_TEST}
    print(f"train {len(train)} {counts(train)}\ntest {len(test)} {counts(test)}\n"
          f"test requests identical to a train request: {overlap}")


if __name__ == "__main__":
    main()
