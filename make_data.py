"""Template-generated conversations for the social media scheduling agent.

  python make_data.py --out data --train 1500 --seed 42

Each example = one request against its own simulated World (seed stored in the example), the full
gold conversation (user -> [tool call -> tool result]* -> answer) and what the grader needs:
expected calls and an answer check. The grader rebuilds the World from the seed, replays the gold calls
to get the expected end state, and compares it with the state the agent left behind.

Test differs from train in: brands (none seen in training), request phrasing, date/time phrasing,
new captions, and the no-tool questions.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tools import NOW, World, call_tool

SYSTEM = ("You are the assistant of a social media scheduling app. You manage the user's brands' Facebook and "
          "Instagram posts. Now is Tuesday 2026-12-01 09:00.")
MONTHS = {11: "November", 12: "December"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# word(s) that show an answer is about this post (they occur in its caption)
TOPIC_CHECK = {"holiday hours": "holiday", "weekend sale": "sale|20%", "giveaway": "giveaway",
               "new arrivals": "arrival", "behind the scenes": "behind the scenes", "team introduction": "team",
               "customer review": "review", "workshop": "workshop", "loyalty card": "loyalty",
               "gift cards": "gift card", "anniversary": "anniversary|five", "christmas special": "christmas",
               "new year offer": "new year|january|15%", "tips": "tip", "staff picks": "staff pick",
               "survey": "survey", "new location": "location", "volunteer day": "volunteer"}

CAPTIONS_TRAIN = [
    "Doors open at 8 tomorrow, see you there!", "Last chance to grab your seat for Friday night.",
    "New week, new goals. What are yours?", "We are hiring! Send us a message to apply.",
    "Rain or shine, we are open all weekend.", "Tag someone who needs to see this.",
    "Our December calendar is out now.", "Thank you for 10,000 followers!",
    "Free parking for all customers this month.", "Something exciting is coming on Friday.",
    "Happy holidays from all of us.", "Bring a friend and you both get 10% off.",
    "Fresh stock every Monday morning.", "Book online in under a minute.",
    "We love seeing your photos, keep tagging us!", "Late opening every Thursday until 9 pm.",
    "Small business, big heart. Thank you for your support.", "Swipe to see the full collection.",
    "Our Saturday market stall is back.", "Vote for your favourite in the comments.",
]
CAPTIONS_TEST = [
    "Winter hours start next week, plan your visit.", "Three days left to enter our photo contest.",
    "Cosy evenings call for something special.", "Our newsletter is out, link in bio.",
    "Meet us at the city fair this Sunday.", "Your feedback shaped our new menu.",
    "Gift wrapping is free all month.", "Thank you for a wonderful year together.",
    "Early birds get a free coffee on Monday.", "Stay tuned for a big announcement.",
]

P = {  # (train phrasings, test phrasings)
    "r_scheduled": (["What's scheduled for {brand} on {date}?", "What posts does {brand} have going out on {date}?",
                     "Show me {brand}'s scheduled posts for {date}.", "Anything planned for {brand} on {date}?",
                     "{brand} schedule for {date}?"],
                    ["Can you check what {brand} is publishing on {date}?",
                     "On {date}, which posts are lined up for {brand}?", "Is {brand} posting anything on {date}?"]),
    "r_stats": (["How many {metric} did {brand}'s {topic} post get?", "What was the {metric} on the {topic} post for {brand}?",
                 "Check the {metric} for {brand}'s {topic} post.", "{brand} {topic} post: how many {metric}?"],
                ["I'm curious how the {topic} post from {brand} did. What {metric} did it get?",
                 "Pull up the {metric} count for the {topic} post on {brand}.",
                 "Did {brand}'s {topic} post do well? Tell me its {metric}."]),
    "r_best": (["When is the best time to post on {platform} for {brand}?", "What's the best posting time for {brand} on {platform}?",
                "Best time to publish on {platform} for {brand}?", "When should {brand} post on {platform}?"],
               ["Based on past results, when do {brand}'s {platform} posts perform best?",
                "Which day and hour work best for {brand} on {platform}?"]),
    "r_drafts": (["How many drafts does {brand} have?", "Count the draft posts for {brand}.",
                  "How many unpublished drafts are there for {brand}?", "Does {brand} have any drafts? How many?"],
                 ["Tell me how many posts are still sitting in drafts for {brand}.",
                  "What's the number of draft posts {brand} has right now?"]),
    "r_brands": (["Which brands do I manage?", "List my brands.", "What brands are on my account?",
                  "Show me all my pages."],
                 ["Remind me which businesses I have connected.", "What pages can you post to for me?"]),
    "w_schedule": (["Schedule {brand}'s {topic} draft for {dt}.", "Please schedule the {topic} post for {brand} on {dt}.",
                    "Set the {brand} {topic} draft to go out {dt}.", "Put {brand}'s {topic} post on the schedule for {dt}."],
                   ["Could you get the {topic} draft from {brand} published on {dt}?",
                    "I'd like {brand}'s {topic} post to go live {dt}.", "Queue up the {topic} draft ({brand}) for {dt}."]),
    "w_unschedule": (["Unschedule {brand}'s {topic} post.", "Cancel the scheduled {topic} post for {brand}.",
                      "Take {brand}'s {topic} post off the schedule.", "Stop the {topic} post for {brand} from going out."],
                     ["We changed our minds about the {topic} post on {brand}. Please pull it from the schedule.",
                      "Hold off on {brand}'s {topic} post, don't let it publish."]),
    "w_caption": (['Change the caption of {brand}\'s {topic} post to "{caption}"',
                   'Update the {topic} post for {brand} with this caption: "{caption}"',
                   'Replace the {brand} {topic} caption with "{caption}"', 'New caption for {brand}\'s {topic} post: "{caption}"'],
                  ['Swap the text on the {topic} post ({brand}) for: "{caption}"',
                   'Can you edit {brand}\'s {topic} post so it says "{caption}"?']),
    "w_create": (['Create a {platform} post for {brand} saying "{caption}" and schedule it for {dt}.',
                  'Make a new {brand} post on {platform}: "{caption}". Schedule it {dt}.',
                  'Post "{caption}" on {brand}\'s {platform} {dt}.', 'Add a {platform} post for {brand}, caption "{caption}", going out {dt}.'],
                 ['Write up a new {platform} post for {brand} with the text "{caption}" and have it publish {dt}.',
                  'For {brand}, I need "{caption}" on {platform}, scheduled for {dt}.']),
}
P["w_past"] = P["w_schedule"]

NO_TOOL_TRAIN = [
    ("How often should a small business post on Instagram?", "For most small businesses, 3 to 5 posts a week is a good "
     "rhythm. Consistency matters more than volume.", ["week|day"]),
    ("What is engagement rate?", "Engagement rate is the share of people who interact with a post (likes, comments, "
     "shares, saves) out of those who saw it or follow you.", ["interact|likes|comments"]),
    ("What's the difference between a Reel and a Story?", "Reels are short videos that stay on your profile and can be "
     "shown to non-followers. Stories disappear after 24 hours and are mostly seen by followers.", ["24|disappear"]),
    ("Give me three hashtag ideas for a bakery.", "#FreshBaked, #BakeryLove and #ShopLocal.", ["#"]),
    ("Write a short caption idea for a coffee shop.", "Fuel your morning: fresh coffee, warm smiles, no rush.", ["coffee"]),
    ("Hi!", "Hello! How can I help with your posts today?", []),
    ("Thanks, that's everything.", "You're welcome! Your posts are in good hands.", []),
    ("What can you do?", "I can list your brands and posts, check post stats and the best times to post, create "
     "posts, schedule or unschedule them and edit captions.", []),
    ("Should I use the same caption on Facebook and Instagram?", "You can, but small changes help: Instagram suits "
     "hashtags and short lines, Facebook suits a bit more context and a link.", ["hashtag|instagram"]),
    ("What is a content pillar?", "A content pillar is a recurring theme your posts are built around, such as tips, "
     "behind the scenes or offers.", ["theme|topic"]),
    ("How long should an Instagram caption be?", "Short captions of one to three lines work well for most posts; "
     "longer ones suit stories or tips.", ["line|short|word|character"]),
    ("Is it better to post in the morning or the evening?", "It depends on your audience. Check your best posting "
     "times, but early evening often works well for local businesses.", ["depend|audience"]),
    ("What does CTA mean in marketing?", "CTA means call to action, the line that tells people what to do next, like "
     "'book now'.", ["call to action"]),
    ("How do I get more followers?", "Post consistently, reply to comments, use relevant hashtags and share content "
     "people want to save or send to friends.", ["consisten|regular|hashtag"]),
    ("What's a good way to reply to a negative review?", "Thank them, apologise for the experience, offer to fix it "
     "and move the conversation to a private message.", ["apolog|sorry|thank"]),
    ("Can you tell me a joke?", "Why did the social media manager break up with the calendar? Too many commitments.", []),
    ("What is organic reach?", "Organic reach is the number of people who see your post without paid promotion.",
     ["paid|without|promotion"]),
    ("Do hashtags still matter on Facebook?", "Much less than on Instagram. One or two relevant ones are enough on "
     "Facebook.", ["instagram|less|few"]),
    ("Suggest a theme for a December post.", "A 'year in review' post thanking customers works well in December.",
     ["year|holiday|christmas|thank"]),
    ("What's the ideal image size for an Instagram post?", "1080 by 1350 pixels (4:5 portrait) takes up the most space "
     "in the feed; 1080 by 1080 square also works.", ["1080"]),
    ("Write a one-line thank-you message for our followers.", "Thank you for being part of our community, we couldn't "
     "do it without you!", ["thank"]),
    ("What is a carousel post?", "A carousel is a single post with several images or videos people can swipe "
     "through.", ["swipe|several|multiple"]),
    ("Should I buy followers?", "No. Bought followers don't engage, they lower your engagement rate and can get your "
     "account flagged.", ["no|don't|not"]),
    ("How many hashtags should I use on Instagram?", "Three to five relevant hashtags is a good starting point.",
     ["3|three|5|five"]),
    ("What's the capital of Italy?", "The capital of Italy is Rome.", ["rome"]),
    ("Good morning!", "Good morning! What would you like to do with your posts today?", []),
    ("Explain what a scheduled post is.", "A scheduled post is written now and published automatically at a time you "
     "choose.", ["automatic|time|later"]),
    ("What does UGC stand for?", "UGC stands for user-generated content: photos or posts made by your customers.",
     ["user-generated|user generated"]),
    ("Give me an idea for a giveaway.", "Ask followers to tag a friend and share their favourite product for a "
     "chance to win a gift card.", ["tag|win|share"]),
    ("Is video better than photos for engagement?", "Short videos usually reach more people, but strong photos still "
     "do well. Mix both.", ["video"]),
]
NO_TOOL_TEST = [
    ("What's the best length for a Facebook post?", ["short|word|line|character|sentence"]),
    ("What is a social media content calendar?", ["plan|schedule"]),
    ("Write a caption idea for a pizza place.", ["pizza"]),
    ("Hello there!", []),
    ("Thank you, that was really helpful!", []),
    ("What does 'impressions' mean on Instagram?", ["seen|shown|view|times"]),
    ("How can I make my posts more engaging?", ["question|video|story|reply|comment"]),
    ("Give me two hashtags for a hair salon.", ["#"]),
    ("What is an influencer?", ["follow|audience"]),
    ("Should I reply to every comment?", ["yes|reply|respond"]),
    ("What's the difference between reach and impressions?", ["reach"]),
    ("What is the capital of Canada?", ["ottawa"]),
    ("Can you suggest a New Year post idea?", ["new year|resolution|goal|thank"]),
    ("Why do my posts get fewer likes than before?", ["algorithm|reach|time|engag|content"]),
    ("What is a call to action? Give one example.", ["call to action|cta|book|buy|shop|sign|click|visit"]),
    ("What's a good alt text for a photo of a croissant?", ["croissant"]),
]


def tc(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def hm(t):
    """'2026-12-05T18:30' -> '18:30'"""
    return t[11:16]


def time_alts(t):
    h, m = int(t[11:13]), int(t[14:16])
    h12 = h % 12 or 12
    ap = "pm" if h >= 12 else "am"
    mm = f":{m:02d}" if m else ""
    return f"{h:02d}:{m:02d}|{h}:{m:02d}|{h12}{mm} {ap}|{h12}{mm}{ap}|{h12}:{m:02d} {ap}|{h12}:{m:02d}{ap}"


def date_words(day, month=12, test=False):
    import datetime as dt
    wd = WEEKDAYS[dt.date(2026, month, day).weekday()]
    mon = MONTHS[month]
    suf = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    if test:
        return random.choice([f"the {day}{suf} of {mon}", f"{wd}, {mon[:3]} {day}", f"2026-{month:02d}-{day:02d}"])
    return random.choice([f"{mon} {day}", f"{mon} {day}{suf}", f"{day} {mon}", f"{mon[:3]} {day}"])


def clock_words(h, m, test=False):
    h12, ap = h % 12 or 12, ("pm" if h >= 12 else "am")
    mm = f":{m:02d}" if m else ""
    if test:
        return random.choice([f"{h12}:{m:02d} {ap.upper()}", f"{h:02d}:{m:02d}", f"{h12}{mm}{ap}"])
    return random.choice([f"{h12}{mm} {ap}", f"{h:02d}:{m:02d}", f"{h12}{mm}{ap}"])


def dt_words(day, h, m, month=12, test=False):
    return f"{date_words(day, month, test)} at {clock_words(h, m, test)}"


def nice(t):
    """'2026-12-05T18:30' -> 'December 5 at 18:30'"""
    return f"{MONTHS[int(t[5:7])]} {int(t[8:10])} at {hm(t)}"


def build(kind, split, seed):
    test = split == "test"
    w = World(seed, split)
    pool = P[kind][1 if test else 0] if kind in P else None
    msgs = [{"role": "system", "content": SYSTEM}]
    calls = []

    def run(name, args):
        calls.append({"name": name, "arguments": args})
        res = call_tool(w, name, args)
        msgs.append({"role": "assistant", "content": tc(name, args)})
        msgs.append({"role": "tool", "content": json.dumps(res)})
        return res

    def say(user):
        if test and random.random() < 0.3:          # some test requests use lower-case brand names
            for b in w.brands:
                user = user.replace(b, b.lower())
        msgs.append({"role": "user", "content": user})

    brand = random.choice(w.brands)
    posts = {pid: p for pid, p in w.posts.items() if p["brand"] == brand}
    by_status = lambda s: [pid for pid, p in posts.items() if p["status"] == s]
    check = {}

    if kind == "r_scheduled":
        sched = by_status("scheduled")
        if random.random() < 0.7:
            day = int(posts[random.choice(sched)]["time"][8:10])
        else:
            used = {int(posts[p]["time"][8:10]) for p in sched}
            day = random.choice([d for d in range(2, 21) if d not in used])
        date = f"2026-12-{day:02d}"
        say(random.choice(pool).format(brand=brand, date=date_words(day, test=test)))
        res = run("list_posts", {"brand": brand, "status": "scheduled", "date": date})
        hits = res["posts"]
        if hits:
            parts = [f"the {p['platform'].title()} post \"{p['caption']}\" at {hm(p['time'])}" for p in hits]
            ans = f"On {MONTHS[12]} {day}, {brand} has " + " and ".join(parts) + "."
            check = {"alts": [TOPIC_CHECK[posts[p['post_id']]['topic']] for p in hits]
                     + [time_alts(p["time"]) for p in hits]}
        else:
            ans = f"{brand} has nothing scheduled on {MONTHS[12]} {day}."
            check = {"any_words": ["nothing", "no posts", "no scheduled", "not have any", "doesn't have any",
                                   "no post", "none", "isn't", "not scheduled"]}
    elif kind == "r_stats":
        pid = random.choice(by_status("published"))
        metric = random.choice(["likes", "reach", "comments", "shares"])
        topic = posts[pid]["topic"]
        say(random.choice(pool).format(brand=brand, topic=topic, metric=metric))
        run("list_posts", {"brand": brand, "status": "published"})
        st = run("get_post_stats", {"post_id": pid})
        ans = (f"The {topic} post reached {st['reach']} people." if metric == "reach"
               else f"The {topic} post got {st[metric]} {metric}.")
        check = {"numbers": [st[metric]]}
    elif kind == "r_best":
        platform = random.choice(["instagram", "facebook"])
        say(random.choice(pool).format(brand=brand, platform=platform.title() if random.random() < .7 else platform))
        r = run("get_best_time", {"brand": brand, "platform": platform})
        ans = f"The best time for {brand} on {platform.title()} is {r['weekday']} at {r['time']}."
        check = {"words": [r["weekday"].lower()], "alts": [time_alts("2026-12-01T" + r["time"])]}
    elif kind == "r_drafts":
        say(random.choice(pool).format(brand=brand))
        r = run("list_posts", {"brand": brand, "status": "draft"})
        n = len(r["posts"])
        ans = f"{brand} has {n} draft{'s' if n != 1 else ''}: " + "; ".join(f"\"{p['caption']}\"" for p in r["posts"]) + "."
        check = {"numbers": [n]}
    elif kind == "r_brands":
        say(random.choice(pool))
        r = run("list_brands", {})
        ans = "You manage " + ", ".join(r["brands"][:-1]) + f" and {r['brands'][-1]}."
        check = {"words": [b.lower() for b in r["brands"]]}
    elif kind in ("w_schedule", "w_past"):
        pid = random.choice(by_status("draft"))
        topic = posts[pid]["topic"]
        if kind == "w_schedule":
            month, day = 12, random.randint(2, 24)
        else:
            month, day = 11, random.randint(5, 30)
        h, m = random.choice([8, 9, 10, 12, 14, 17, 18, 19, 20]), random.choice([0, 0, 0, 30])
        t = f"2026-{month:02d}-{day:02d}T{h:02d}:{m:02d}"
        say(random.choice(pool).format(brand=brand, topic=topic, dt=dt_words(day, h, m, month, test)))
        run("list_posts", {"brand": brand, "status": "draft"})
        r = run("schedule_post", {"post_id": pid, "time": t})
        if kind == "w_schedule":
            ans = f"Done. {brand}'s {topic} post is scheduled for {nice(t)}."
        else:
            ans = (f"I couldn't schedule it: {nice(t)} is in the past (it is now {nice(NOW)}). "
                   "Please give me a future date.")
            check = {"any_words": ["past", "already passed", "has passed", "cannot", "can't", "couldn't",
                                   "could not", "unable", "not possible", "future"]}
    elif kind == "w_unschedule":
        pid = random.choice(by_status("scheduled"))
        topic = posts[pid]["topic"]
        say(random.choice(pool).format(brand=brand, topic=topic))
        run("list_posts", {"brand": brand, "status": "scheduled"})
        run("unschedule_post", {"post_id": pid})
        ans = f"Done. The {topic} post is no longer scheduled; it is back in {brand}'s drafts."
    elif kind == "w_caption":
        pid = random.choice(by_status("draft") + by_status("scheduled"))
        topic = posts[pid]["topic"]
        cap = random.choice(CAPTIONS_TEST if test else CAPTIONS_TRAIN)
        say(random.choice(pool).format(brand=brand, topic=topic, caption=cap))
        run("list_posts", {"brand": brand})
        run("update_caption", {"post_id": pid, "caption": cap})
        ans = f"Updated. The {topic} post now reads: \"{cap}\""
    elif kind == "w_create":
        platform = random.choice(["instagram", "facebook"])
        cap = random.choice(CAPTIONS_TEST if test else CAPTIONS_TRAIN)
        day, h, m = random.randint(2, 24), random.choice([8, 9, 11, 12, 17, 18, 19, 20]), random.choice([0, 0, 30])
        t = f"2026-12-{day:02d}T{h:02d}:{m:02d}"
        say(random.choice(pool).format(brand=brand, platform=platform.title(), caption=cap, dt=dt_words(day, h, m, test=test)))
        r = run("create_post", {"brand": brand, "platform": platform, "caption": cap})
        run("schedule_post", {"post_id": r["post_id"], "time": t})
        ans = f"Created the {platform.title()} post for {brand} and scheduled it for {nice(t)}."
    elif kind == "none":
        if test:
            user, alts = NO_TOOL_TEST[seed % len(NO_TOOL_TEST)]
            ans = None
        else:
            user, ans, alts = random.choice(NO_TOOL_TRAIN)
        say(user)
        check = {"alts": alts}
    else:
        raise ValueError(kind)
    if ans is not None:
        msgs.append({"role": "assistant", "content": ans})
    return {"type": kind, "split": split, "world_seed": seed, "user": msgs[1]["content"], "messages": msgs,
            "expected_calls": calls, "check": check}


MIX_TRAIN = {"r_scheduled": .10, "r_stats": .12, "r_best": .08, "r_drafts": .07, "r_brands": .03,
             "w_schedule": .12, "w_unschedule": .08, "w_caption": .09, "w_create": .11, "w_past": .05, "none": .15}
MIX_TEST = {"r_scheduled": 10, "r_stats": 12, "r_best": 8, "r_drafts": 8, "r_brands": 4,
            "w_schedule": 12, "w_unschedule": 8, "w_caption": 8, "w_create": 10, "w_past": 4, "none": 16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train, test = [], []
    for kind, frac in MIX_TRAIN.items():
        train += [build(kind, "train", random.randrange(10**9)) for _ in range(round(frac * a.train))]
    random.shuffle(train)
    for kind, n in MIX_TEST.items():
        test += [build(kind, "test", 10**9 + i if kind != "none" else i) for i in range(n)]
    for i, x in enumerate(train):
        x["id"] = f"train{i:04d}"
    for i, x in enumerate(test):
        x["id"] = f"test{i:03d}"
    for name, rows in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    seen = {x["user"] for x in train}
    counts = lambda rows: {k: sum(r["type"] == k for r in rows) for k in MIX_TEST}
    print(f"train {len(train)} {counts(train)}\ntest {len(test)} {counts(test)}\n"
          f"test requests identical to a train request: {sum(x['user'] in seen for x in test)}")


if __name__ == "__main__":
    main()
