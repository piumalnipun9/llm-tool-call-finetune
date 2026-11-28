"""Simulated social media scheduler: brands, posts and the eight tools the agent can call.

Every conversation runs against its own World, built from a seed. Post ids are random, so the model
cannot guess them: it has to look a post up (list_posts) before it can act on it.
"Now" is fixed at Tuesday 2026-12-01 09:00, so dates and "in the past" checks are deterministic.
"""
from __future__ import annotations

import copy
import random
import string

NOW = "2026-12-01T09:00"
PLATFORMS = ("instagram", "facebook")

# fictional businesses; the test set uses brands that never appear in training
BRANDS_TRAIN = ["Brew Lab Cafe", "Lotus Yoga Studio", "Peak Outdoor Gear", "Bloom Florist", "Urban Bites",
                "Pixel Repair", "Sunny Paws Grooming", "Harbor Bakery", "Nova Fitness", "Cedar Books",
                "Spice Route Kitchen", "Wave Surf School"]
BRANDS_TEST = ["Maple Dental", "Ember Pizza", "Lumen Photography", "Velvet Salon", "Kite Travel", "Orbit Games"]

# topic key (how a user refers to the post) -> caption
TOPICS = {
    "holiday hours": "Our holiday opening hours are here: we close early on Dec 24 and reopen on Dec 27.",
    "weekend sale": "This weekend only: 20% off everything in store and online.",
    "giveaway": "Giveaway time! Like this post and tag a friend to win a $50 gift card.",
    "new arrivals": "Fresh new arrivals just landed. Come and see what's new this week.",
    "behind the scenes": "A quick look behind the scenes at how our team gets ready every morning.",
    "team introduction": "Meet the team! Say hello to the people who make it all happen.",
    "customer review": "Thank you for the kind words! This week's customer review made our day.",
    "workshop": "Join our free workshop next Saturday. Spots are limited, so sign up early.",
    "loyalty card": "Our new loyalty card is here: every tenth visit is on us.",
    "gift cards": "Gift cards are now available in any amount, the easy present for everyone.",
    "anniversary": "We are turning five! Thank you for five amazing years together.",
    "christmas special": "Our Christmas special is back for December. Ask us about it on your next visit.",
    "new year offer": "Start the new year right with 15% off your first booking in January.",
    "tips": "Three quick tips from our team to get more out of every visit.",
    "staff picks": "Staff picks of the month: the favourites our team cannot stop talking about.",
    "survey": "Help us improve! Take our two-minute survey and tell us what you think.",
    "new location": "Big news: we are opening a second location downtown next month.",
    "volunteer day": "Our team spent the day volunteering at the community garden.",
}
METRICS = ("likes", "reach", "comments", "shares")


def _iso(day: int, hour: int, minute: int = 0, month: int = 12) -> str:
    return f"2026-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}"


class World:
    """All brands of one split with their posts. Tools mutate it; the grader compares end states."""

    def __init__(self, seed: int, split: str = "train"):
        rng = random.Random(seed)
        self.seed, self.split = seed, split
        self.brands = list(BRANDS_TRAIN if split == "train" else BRANDS_TEST)
        self._ids = random.Random(seed * 7919 + 1)
        self.posts: dict[str, dict] = {}
        self.best = {}
        for b in self.brands:
            topics = rng.sample(sorted(TOPICS), 4 + 4 + 3)
            n_pub, n_sch, n_dr = rng.randint(2, 4), rng.randint(2, 4), rng.randint(1, 3)
            for i, t in enumerate(topics[:n_pub + n_sch + n_dr]):
                post = {"brand": b, "platform": rng.choice(PLATFORMS), "topic": t, "caption": TOPICS[t]}
                if i < n_pub:
                    post |= {"status": "published",
                             "time": _iso(rng.randint(2, 28), rng.choice([9, 12, 17, 19]), month=11),
                             "stats": {"reach": rng.randint(300, 9000), "likes": rng.randint(15, 900),
                                       "comments": rng.randint(0, 120), "shares": rng.randint(0, 80)}}
                elif i < n_pub + n_sch:
                    post |= {"status": "scheduled",
                             "time": _iso(rng.randint(2, 20), rng.choice([8, 10, 12, 15, 18, 20]),
                                          rng.choice([0, 0, 30]))}
                else:
                    post |= {"status": "draft", "time": None}
                self.posts[self.new_id()] = post
            self.best[b] = {p: {"weekday": rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                                                       "Saturday", "Sunday"]),
                                "time": f"{rng.choice([8, 11, 12, 17, 18, 19, 20]):02d}:00"} for p in PLATFORMS}

    def new_id(self) -> str:
        return "p_" + "".join(self._ids.choices(string.ascii_lowercase + string.digits, k=5))

    def snapshot(self) -> dict:
        return copy.deepcopy(self.posts)

    def brand(self, name):
        name = str(name or "").strip().lower()
        return next((b for b in self.brands if b.lower() == name), None)

    @staticmethod
    def public(pid, p):
        return {"post_id": pid, "platform": p["platform"], "status": p["status"], "time": p["time"],
                "caption": p["caption"]}


# ------------------------------------------------------------------ tools
def list_brands(w: World):
    return {"brands": w.brands}


def list_posts(w: World, brand, status=None, date=None):
    b = w.brand(brand)
    if not b:
        return {"error": f"no brand named '{brand}'. Use list_brands to see your brands."}
    if status is not None and status not in ("draft", "scheduled", "published"):
        return {"error": "status must be draft, scheduled or published"}
    out = [World.public(pid, p) for pid, p in w.posts.items()
           if p["brand"] == b and (status is None or p["status"] == status)
           and (date is None or (p["time"] or "").startswith(str(date)))]
    return {"brand": b, "posts": out}


def get_post_stats(w: World, post_id):
    p = w.posts.get(post_id)
    if not p:
        return {"error": f"no post with id '{post_id}'"}
    if p["status"] != "published":
        return {"error": f"post {post_id} is {p['status']}, stats exist only for published posts"}
    return {"post_id": post_id, **p["stats"]}


def get_best_time(w: World, brand, platform):
    b = w.brand(brand)
    if not b:
        return {"error": f"no brand named '{brand}'"}
    if platform not in PLATFORMS:
        return {"error": "platform must be instagram or facebook"}
    return {"brand": b, "platform": platform, **w.best[b][platform]}


def create_post(w: World, brand, platform, caption):
    b = w.brand(brand)
    if not b:
        return {"error": f"no brand named '{brand}'"}
    if platform not in PLATFORMS:
        return {"error": "platform must be instagram or facebook"}
    if not str(caption).strip():
        return {"error": "caption is empty"}
    pid = w.new_id()
    w.posts[pid] = {"brand": b, "platform": platform, "topic": None, "caption": str(caption).strip(),
                    "status": "draft", "time": None}
    return {"post_id": pid, "status": "draft"}


def _valid_time(t):
    import datetime as dt
    try:
        return dt.datetime.strptime(str(t), "%Y-%m-%dT%H:%M").strftime("%Y-%m-%dT%H:%M")
    except ValueError:
        return None


def schedule_post(w: World, post_id, time):
    p = w.posts.get(post_id)
    if not p:
        return {"error": f"no post with id '{post_id}'"}
    if p["status"] == "published":
        return {"error": f"post {post_id} is already published"}
    t = _valid_time(time)
    if not t:
        return {"error": "time must be YYYY-MM-DDTHH:MM"}
    if t <= NOW:
        return {"error": f"{t} is in the past (now is {NOW})"}
    p["status"], p["time"] = "scheduled", t
    return {"post_id": post_id, "status": "scheduled", "time": t}


def unschedule_post(w: World, post_id):
    p = w.posts.get(post_id)
    if not p:
        return {"error": f"no post with id '{post_id}'"}
    if p["status"] != "scheduled":
        return {"error": f"post {post_id} is {p['status']}, not scheduled"}
    p["status"], p["time"] = "draft", None
    return {"post_id": post_id, "status": "draft"}


def update_caption(w: World, post_id, caption):
    p = w.posts.get(post_id)
    if not p:
        return {"error": f"no post with id '{post_id}'"}
    if p["status"] == "published":
        return {"error": f"post {post_id} is already published and cannot be edited"}
    p["caption"] = str(caption).strip()
    return {"post_id": post_id, "caption": p["caption"]}


FUNCTIONS = {f.__name__: f for f in (list_brands, list_posts, get_post_stats, get_best_time, create_post,
                                     schedule_post, unschedule_post, update_caption)}
WRITE_TOOLS = {"create_post", "schedule_post", "unschedule_post", "update_caption"}


def call_tool(world: World, name: str, args: dict):
    if name not in FUNCTIONS:
        return {"error": f"unknown tool '{name}'"}
    try:
        return FUNCTIONS[name](world, **args)
    except TypeError as e:
        return {"error": f"bad arguments: {e}"}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
TOOLS = [
    _fn("list_brands", "List the brands (Facebook Pages) this account manages.", {}, []),
    _fn("list_posts", "List a brand's posts with their ids, status, time and caption.",
        {"brand": {**_S, "description": "brand name"},
         "status": {**_S, "enum": ["draft", "scheduled", "published"], "description": "optional filter"},
         "date": {**_S, "description": "optional filter, YYYY-MM-DD"}}, ["brand"]),
    _fn("get_post_stats", "Reach, likes, comments and shares of a published post.",
        {"post_id": _S}, ["post_id"]),
    _fn("get_best_time", "Best weekday and time to post for a brand on a platform, from past results.",
        {"brand": _S, "platform": {**_S, "enum": list(PLATFORMS)}}, ["brand", "platform"]),
    _fn("create_post", "Create a new draft post for a brand. Returns its post_id.",
        {"brand": _S, "platform": {**_S, "enum": list(PLATFORMS)}, "caption": _S},
        ["brand", "platform", "caption"]),
    _fn("schedule_post", "Schedule a draft post to publish at a time.",
        {"post_id": _S, "time": {**_S, "description": "YYYY-MM-DDTHH:MM, 24-hour"}}, ["post_id", "time"]),
    _fn("unschedule_post", "Cancel a scheduled post; it goes back to draft.", {"post_id": _S}, ["post_id"]),
    _fn("update_caption", "Replace the caption of a draft or scheduled post.",
        {"post_id": _S, "caption": _S}, ["post_id", "caption"]),
]
