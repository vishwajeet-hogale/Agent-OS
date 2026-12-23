"""agent-os LangGraph diagram. Layout by hand; nodes and edges match build_orchestrator().get_graph(xray=1).

Re-render (Pillow is not a project dependency): uv run --with pillow python docs/langgraph.py docs/langgraph.png
"""

import itertools
import math
import sys

from PIL import Image, ImageDraw, ImageFont

S = 2
W, H = 1800, 1672
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"


def f(size, face=0):
    return ImageFont.truetype(FONT, int(size * S), index=face)


def mono(size):
    return ImageFont.truetype(MONO, int(size * S), index=0)


REG, BOLD, MED = 0, 1, 10
BG, INK, MUTED, LINE = "#fbfbfa", "#1f2328", "#6b7280", "#9aa3ae"
C = {
    "orch": ("#6d4aff", "#f1edff"),
    "agent": ("#2563eb", "#eaf1ff"),
    "step": ("#475569", "#ffffff"),
    "ask": ("#d97706", "#fff4e0"),
    "batch": ("#059669", "#e5f6ee"),
    "ext": ("#dc2626", "#fdecec"),
    "end": ("#1f2328", "#1f2328"),
}

img = Image.new("RGB", (W * S, H * S), BG)
d = ImageDraw.Draw(img)


def P(pts):
    return [(x * S, y * S) for x, y in pts]


def rbox(b, fill, outline, width=2, r=10, dash=False):
    x0, y0, x1, y1 = b
    d.rounded_rectangle(
        (x0 * S, y0 * S, x1 * S, y1 * S),
        radius=r * S,
        fill=fill,
        outline=outline,
        width=int(width * S),
    )


def text(xy, s, font, fill=INK, anchor="la"):
    d.text((xy[0] * S, xy[1] * S), s, font=font, fill=fill, anchor=anchor)


def node(x0, y0, x1, label, kind="step", h=46, size=16, sub=None):
    accent, fill = C[kind]
    rbox((x0, y0, x1, y0 + h), fill, accent, width=2.5 if kind != "step" else 1.6)
    cy = y0 + h / 2 - (7 if sub else 0)
    text(
        ((x0 + x1) / 2, cy),
        label,
        mono(size) if kind in ("step", "ask", "batch", "ext") else f(size, BOLD),
        INK,
        "mm",
    )
    if sub:
        text(((x0 + x1) / 2, cy + 17), sub, f(11.5, MED), accent, "mm")
    return {
        "l": (x0, y0 + h / 2),
        "r": (x1, y0 + h / 2),
        "t": ((x0 + x1) / 2, y0),
        "b": ((x0 + x1) / 2, y0 + h),
        "cx": (x0 + x1) / 2,
        "y0": y0,
        "y1": y0 + h,
    }


def terminal(x, y, label):
    r = 19
    d.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=INK)
    text((x, y), label, f(8.5, BOLD), "#ffffff", "mm")
    return {"l": (x - r, y), "r": (x + r, y), "t": (x, y - r), "b": (x, y + r)}


def dashed(p0, p1, color, width):
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    n = max(1, int(length / 9))
    for i in range(0, n, 2):
        a, b = i / n, min(1, (i + 1) / n)
        d.line(
            P([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)]),
            fill=color,
            width=int(width * S),
        )


def arrow(pts, color=LINE, width=2, dash=False, head=True):
    for a, b in itertools.pairwise(pts):
        if dash:
            dashed(a, b, color, width)
        else:
            d.line(P([a, b]), fill=color, width=int(width * S))
    if head:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ang = math.atan2(y1 - y0, x1 - x0)
        size = 9
        left = (x1 - size * math.cos(ang - 0.45), y1 - size * math.sin(ang - 0.45))
        right = (x1 - size * math.cos(ang + 0.45), y1 - size * math.sin(ang + 0.45))
        d.polygon(P([(x1, y1), left, right]), fill=color)


def label(xy, s, color=MUTED, size=12, anchor="la", bg=True):
    font = f(size, MED)
    if bg:
        bb = d.textbbox((xy[0] * S, xy[1] * S), s, font=font, anchor=anchor)
        d.rectangle((bb[0] - 4 * S, bb[1] - 2 * S, bb[2] + 4 * S, bb[3] + 2 * S), fill=BG)
    text(xy, s, font, color, anchor)


def section(b, title, color):
    rbox(b, "#ffffff", "#dde1e6", width=1.5, r=16)
    text((b[0] + 22, b[1] + 18), title, f(19, BOLD), color)


# ---------------------------------------------------------------- title
text((40, 26), "agent-os · LangGraph", f(30, BOLD))
text(
    (40, 66),
    "The orchestrator graph, each agent's subgraph, and the outreach subgraph expanded "
    "(nodes and edges as in build_orchestrator().get_graph(xray=1))",
    f(15, MED),
    MUTED,
)

# ---------------------------------------------------------------- orchestrator
section((24, 100, 1776, 590), "Orchestrator", C["orch"][0])
y1 = 170
st = terminal(60, y1 + 23, "START")
start = node(100, y1, 210, "start", "orch")
cls = node(270, y1, 470, "classify_intent", "orch", sub="model + worked examples")
chk = node(560, y1, 790, "check_requirements", "orch", sub="fill fields, find gaps")
plan = node(900, y1, 1030, "plan", "orch", sub="depends_on order")
conf = node(300, y1 + 100, 470, "confirm_intent", "ask", sub="asks you: yes/no")
ask = node(560, y1 + 100, 700, "ask_user", "ask", sub="asks for a gap")
give = node(760, y1 + 100, 880, "give_up", "orch")
gend = terminal(930, y1 + 123, "END")

arrow([st["r"], start["l"]])
arrow([start["r"], cls["l"]])
arrow([cls["r"], chk["l"]], dash=True)
arrow([(cls["cx"] + 15, cls["y1"]), (cls["cx"] + 15, conf["y0"])], dash=True)
arrow([conf["r"], (520, conf["r"][1]), (520, chk["l"][1] + 12), (chk["l"][0], chk["l"][1] + 12)])
arrow([(615, chk["y1"]), (615, ask["y0"])], dash=True)
arrow([(650, ask["y0"]), (650, chk["y1"])])
arrow([(760, chk["y1"]), (790, give["y0"])], dash=True)
arrow([give["r"], gend["l"]])
arrow([chk["r"], plan["l"]], dash=True)
label((620, conf["y1"] + 8), "max rounds, then give up", size=11)

# agents row
names = [
    "resume_matcher",
    "outreach",
    "contact_finder",
    "inbox_watcher",
    "db_assistant",
    "interview_log",
    "interview_coach",
    "memory_curator",
    "general_chat",
]
ay, aw, gap, ax0 = 382, 168, 18, 72
agents = {}
for i, n in enumerate(names):
    x = ax0 + i * (aw + gap)
    agents[n] = node(x, ay, x + aw, n, "agent", h=52, size=15)
bus_top = 345
arrow([plan["b"], (plan["cx"], bus_top)], head=False)
d.line(
    P([(agents[names[0]]["cx"], bus_top), (agents[names[-1]]["cx"], bus_top)]),
    fill=LINE,
    width=2 * S,
)
for n in names:
    arrow([(agents[n]["cx"], bus_top), agents[n]["t"]], dash=True)
label(
    (plan["cx"] + 12, bus_top - 26),
    "Send(agent, input): every ready step, in parallel",
    C["orch"][0],
    12.5,
)

bus_bot = 470
for n in names:
    arrow([agents[n]["b"], (agents[n]["cx"], bus_bot)], head=False)
d.line(
    P([(agents[names[0]]["cx"], bus_bot), (agents[names[-1]]["cx"], bus_bot)]),
    fill=LINE,
    width=2 * S,
)
gate = node(820, 500, 940, "gate", "orch", h=44)
agg = node(1010, 500, 1170, "aggregate", "orch", h=44, sub=None)
aend = terminal(1220, 522, "END")
arrow([(880, bus_bot), gate["t"]])
arrow([gate["r"], agg["l"]], dash=True)
arrow([agg["r"], aend["l"]])
arrow(
    [gate["l"], (44, 522), (44, bus_top), (agents[names[0]]["cx"] - 30, bus_top)],
    dash=True,
    color=C["orch"][0],
)
label(
    (60, 530),
    "next ready steps (e.g. outreach after resume_matcher hands it the resume)",
    C["orch"][0],
    12,
)
label((1250, 515), "one answer · remembers the last contact", size=12, bg=False)

# outreach box highlight + link
ob = agents["outreach"]
rbox(
    (ob["l"][0] - 5, ob["y0"] - 5, ob["r"][0] + 5, ob["y1"] + 5),
    None,
    C["batch"][0],
    width=2.5,
    r=12,
)

# ---------------------------------------------------------------- outreach subgraph
OY = 620
section((24, OY, 1776, 1100), "outreach subgraph", C["agent"][0])
label(
    (260, OY + 21),
    "the green-outlined agent above: one person, or several people at a company (new, in green)",
    C["batch"][0],
    14,
    bg=False,
)

top_route, loop_route = OY + 62, OY + 46
by = OY + 92  # batch row
my = OY + 196  # main row
ost = terminal(56, my - 30, "START")
choose = node(96, by, 286, "choose_people", "batch", sub="asks: who? 1,3 · all · new")
role = node(330, by, 490, "ask_role", "batch", sub="asks once: which role?")
nxt = node(540, by, 700, "next_person", "batch", sub="person 2 of 5…")
revise = node(1190, by, 1310, "revise", "step", sub="find/replace edits")

resolve = node(96, my, 216, "resolve", sub="who is it")
decide = node(256, my, 376, "decide", sub="step from dates")
email = node(416, my, 576, "ensure_email", "ask", sub="asks if missing")
details = node(616, my, 806, "ensure_details", "ask", sub="asks title/company")
pick = node(846, my, 1006, "pick_resume", sub="role + title, hybrid")
draft = node(1046, my, 1146, "draft", sub="template")
approve = node(1190, my, 1310, "approve", "ask", sub="your approval")
send = node(1350, my, 1450, "send", "ext", sub="token · MCP")
finish = node(1490, my, 1590, "finish")
oend = terminal(1650, my + 23, "END")
collect = node(1490, my + 140, 1590, "collect", "batch", sub="next or wrap up")
cend = terminal(1650, my + 163, "END")

arrow([ost["t"], (56, choose["l"][1]), choose["l"]], color=C["batch"][0], dash=True)
label((84, by + 54), "people at a company", C["batch"][0], 11.5, bg=False)
label((84, my - 16), "one person", MUTED, 11.5, bg=False)
arrow([ost["b"], (56, resolve["l"][1]), resolve["l"]], dash=True)
arrow([choose["r"], role["l"]], color=C["batch"][0], dash=True)
arrow([role["r"], nxt["l"]], color=C["batch"][0])
arrow(
    [nxt["b"], (nxt["cx"], my - 18), (decide["cx"] + 20, my - 18), (decide["cx"] + 20, my)],
    color=C["batch"][0],
)
arrow([resolve["r"], decide["l"]])
arrow([decide["r"], email["l"]], dash=True)
arrow([email["r"], details["l"]], dash=True)
arrow([details["r"], pick["l"]], dash=True)
arrow([pick["r"], draft["l"]])
arrow([draft["r"], approve["l"]], dash=True)
arrow([approve["r"], send["l"]], dash=True)
arrow([send["r"], finish["l"]])
arrow([finish["r"], oend["l"]], dash=True)
arrow([(1230, approve["y0"]), (1230, revise["y1"])], dash=True)
arrow([(1270, revise["y1"]), (1270, approve["y0"])])
label((1318, by + 56), "[c]hange: edit, keep the template", size=11.5, bg=False)
# ensure_email -> decide (switched to a saved contact)
arrow(
    [(450, email["y1"]), (450, email["y1"] + 16), (340, email["y1"] + 16), (340, decide["y1"])],
    dash=True,
)
label((395, email["y1"] + 22), "same email as a saved contact", size=10.5, anchor="ma")
# skips -> finish
skip_y = my + 100
for nd in (decide, email, details, draft):
    x = nd["cx"] - (20 if nd is decide else 0) if nd is not email else nd["cx"] + 40
    arrow([(x, nd["y1"]), (x, skip_y)], dash=True, head=False, color="#b8bfc8")
arrow([(296, skip_y), (1530, skip_y), (1530, finish["y1"])], dash=True, color="#b8bfc8")
label(
    (1070, skip_y + 6),
    "skip: replied · follow-up not due · no email · empty template",
    size=11.5,
    anchor="ma",
)
# approve -> finish (rejected)
arrow(
    [
        (1300, approve["y1"]),
        (1300, approve["y1"] + 30),
        (1560, approve["y1"] + 30),
        (1560, finish["y1"]),
    ],
    dash=True,
    color="#b8bfc8",
)
label((1380, approve["y1"] + 36), "rejected", size=11)
# choose_people -> finish (nobody / no contacts)
arrow(
    [
        (choose["cx"] - 40, choose["y0"]),
        (choose["cx"] - 40, top_route),
        (1555, top_route),
        (1555, finish["y0"]),
    ],
    dash=True,
    color="#b8bfc8",
)
label((900, top_route - 9), "no contacts there / nobody picked", size=11, anchor="ma")
# finish -> collect (batch), collect -> next_person loop / END
arrow([finish["b"], collect["t"]], color=C["batch"][0], dash=True)
label((1598, my + 92), "batch", C["batch"][0], 11, bg=False)
arrow([collect["r"], cend["l"]], color=C["batch"][0], dash=True)
arrow(
    [
        (collect["r"][0], collect["r"][1] + 12),
        (1730, collect["r"][1] + 12),
        (1730, loop_route),
        (nxt["cx"], loop_route),
        (nxt["cx"], nxt["y0"]),
    ],
    color=C["batch"][0],
    dash=True,
)
label(
    (1120, loop_route - 9),
    "more people picked: next one (the daily send limit stops the rest)",
    C["batch"][0],
    11.5,
    anchor="ma",
)

tools_y = 1036
text((48, tools_y), "tools:", f(13, BOLD), INK)
text(
    (100, tools_y),
    "contacts.find · contacts.search · contacts.upsert · outreach.get / update / sends_today · resumes.index · "
    "resumes.search (keyword + pgvector) · chats.search",
    f(13, MED),
    MUTED,
)
text(
    (100, tools_y + 22),
    "MCP: coldmail.list_templates · coldmail.render_template · ",
    f(13, MED),
    MUTED,
)
w = d.textlength("MCP: coldmail.list_templates · coldmail.render_template · ", font=f(13, MED)) / S
text(
    (100 + w, tools_y + 22),
    "coldmail.send_email (one-time approval token, dry_run)",
    f(13, BOLD),
    C["ext"][0],
)
w2 = d.textlength("coldmail.send_email (one-time approval token, dry_run)", font=f(13, BOLD)) / S
text((100 + w + w2, tools_y + 22), " · gmail.search_threads (read-only)", f(13, MED), MUTED)

# ---------------------------------------------------------------- other agents
CY = 1130
section((24, CY, 1776, CY + 422), "The other agent subgraphs", C["agent"][0])
panels = [
    (
        "resume_matcher",
        [
            ("load_jd", "step"),
            ("index", "step"),
            ("retrieve", "step"),
            ("rank", "step"),
            ("keywords", "step"),
        ],
        "resumes.index · resumes.search · pdf.extract",
    ),
    (
        "inbox_watcher",
        [("fetch", "step"), ("classify", "step"), ("due", "step")],
        "gmail.search_threads · gmail.get_thread (read-only) · outreach.update",
    ),
    (
        "db_assistant",
        [("plan_and_read", "step"), ("approve", "ask"), ("apply", "ext")],
        "db.schema · db.query (read-only) · db.execute (your approval)",
    ),
    (
        "memory_curator",
        [("gather", "step"), ("propose", "step"), ("approve", "ask"), ("write", "ext")],
        "memory.activity · memory.write (your approval)",
    ),
    ("contact_finder", [("find", "step")], "contacts.search · contacts.companies"),
    (
        "interview_log",
        [("save_and_score", "step")],
        "interviews.add · interviews.save_scores · pdf.extract",
    ),
    (
        "interview_coach",
        [("load", "step"), ("report", "step")],
        "interviews.list · interviews.save_scores",
    ),
    ("general_chat", [("chat", "step")], "chats.search · chats.session (long-term chat memory)"),
]
pw, ph = 420, 170
for i, (name, steps, tools) in enumerate(panels):
    col, row = i % 4, i // 4
    x0, y0 = 44 + col * (pw + 14), CY + 54 + row * (ph + 14)
    rbox((x0, y0, x0 + pw, y0 + ph), "#fafbfc", "#e3e7eb", width=1.2, r=12)
    text((x0 + 14, y0 + 12), name, f(15, BOLD), C["agent"][0])
    font = mono(12.5)
    x, y = x0 + 14, y0 + 52
    prev = None
    for s, kind in steps:
        wdt = d.textlength(s, font=font) / S + 16
        if x + wdt > x0 + pw - 10:
            x, y = x0 + 14, y + 56
            prev = None
        nd = node(x, y, x + wdt, s, kind, h=34, size=12.5)
        if prev:
            arrow([prev["r"], nd["l"]])
        prev = nd
        x += wdt + 16
    text((x0 + 14, y0 + ph - 28), tools, f(11.5, MED), MUTED)

# ---------------------------------------------------------------- legend
LY = CY + 446
items = [
    ("orch", "orchestrator node"),
    ("agent", "agent (subgraph)"),
    ("step", "agent step"),
    ("ask", "pauses to ask you (interrupt)"),
    ("batch", "new: several people at a company"),
    ("ext", "external action / write (needs your approval)"),
]
x = 44
for kind, s in items:
    accent, fill = C[kind]
    rbox((x, LY, x + 26, LY + 20), fill, accent, width=2, r=5)
    text((x + 34, LY + 10), s, f(13, MED), INK, "lm")
    x += 34 + d.textlength(s, font=f(13, MED)) / S + 30
arrow([(x, LY + 10), (x + 40, LY + 10)])
text((x + 48, LY + 10), "always", f(13, MED), INK, "lm")
arrow([(x + 110, LY + 10), (x + 150, LY + 10)], dash=True)
text((x + 158, LY + 10), "conditional", f(13, MED), INK, "lm")
text(
    (44, LY + 46),
    "Every pause is a LangGraph interrupt, checkpointed in Postgres; the chat resumes the same thread with your answer. "
    "Agents never pick tools themselves: their code calls tools through a ToolBox that enforces each manifest's allowlist.",
    f(12.5, MED),
    MUTED,
)

img.save(sys.argv[1])
print("saved", img.size)
