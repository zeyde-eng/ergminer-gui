"""Streamlit GUI for visualising the ERGminer mining process.

Tabs:
    1. Load Data          - upload a CSV/XES event log and map its columns.
    2. Mining             - mine an Event Relationship Graph (ERG) and inspect it.
    3. State Variables    - view state variables, update equations and guards.
    4. Playback/Conformance - simulate the ERG and compare it with the log.
    5. Replay             - animate the log and one simulation run on the ERG.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile

import pandas as pd
import streamlit as st

import ergminer
from ergminer import DelayConfig, ERGMiner, conformance_erg, erg_to_ergml, play_out
from ergminer.erg_playback import ERGPlayback

LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "icon", "ergminer_logo.png")
TAB_ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "icon", "ergminer_icon_only.png")

st.set_page_config(page_title="ERGminer GUI", page_icon=TAB_ICON, layout="wide")

# Session state holds data/results across Streamlit reruns.
SS = st.session_state
for key in ("raw_df", "log_df", "cols", "miner", "erg", "sim_log", "trace", "pb_log", "conf",
            "replay"):
    SS.setdefault(key, None)


# ── Helpers ──────────────────────────────────────────────────────────────────
class RecordingPlayback(ERGPlayback):
    """ERGPlayback that records the global state after every processed event."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace: list[dict] = []

    def _process(self, time, case_id, node_id):
        """Process the event, then snapshot time, node, queue size and state."""
        super()._process(time, case_id, node_id)
        waiting = sum(len(q) for q in self._waiting.values())
        self.trace.append({"time": float(time), "case_id": case_id, "node": node_id,
                           "waiting": waiting, **dict(self.state)})


def run_recorded_playback(erg, sim_time: float, seed: int):
    """Simulate *erg* once and return (state trace, completed-case event log)."""
    # Playback reads ERGML from disk, so write it to a temp file first.
    xml = erg_to_ergml(erg, sim_time=sim_time)
    with tempfile.NamedTemporaryFile("w", suffix=".ergml", delete=False,
                                     encoding="utf-8") as f:
        f.write(xml)
        path = f.name
    try:
        pb = RecordingPlayback(path, sim_time=sim_time, seed=seed)
        pb.run()
        return pd.DataFrame(pb.trace), pb.get_event_log()
    finally:
        os.remove(path)


# Arc colour per arc type in the graph.
ARC_COLORS = {"DF": "black", "DF_Res": "#1f77b4", "InterArrival": "#2ca02c",
              "SyntheticStart": "gray", "SyntheticEnd": "gray"}
HIGHLIGHT_COLOR = "#F2B84B"


def _q(s) -> str:
    """Escape a string for use inside a quoted DOT label."""
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def erg_dot(erg, highlight: str | None = None) -> str:
    """Build a Graphviz DOT string for *erg*, optionally highlighting one node."""
    lines = ["digraph ERG {", "  rankdir=LR;",
             '  node [shape=box, fontname="Helvetica"];',
             '  edge [fontname="Helvetica", fontsize=10];']
    # Nodes: name, event type and state-update equations.
    for n in erg.nodes.values():
        label = [n.name, f"({n.event_type})"]
        if n.state_update_equations:
            label.append("{" + "\n".join(n.state_update_equations) + "}")
        shape = "ellipse" if n.name in erg.start_events | erg.end_events else "box"
        style = (f', style=filled, fillcolor="{HIGHLIGHT_COLOR}"'
                 if n.name == highlight else "")
        lines.append(f'  "{_q(n.name)}" [label="{_q(chr(10).join(label))}", '
                     f'shape={shape}{style}];')
    # Arcs: probability, guard and delay; dashed = immediate, solid = delayed.
    for a in erg.arcs:
        label = [f"p={a.probability:.2f}"]
        if a.guard_condition and not str(a.guard_condition).startswith("p="):
            label.append(f"[{a.guard_condition}]")
        if not a.is_immediate:
            label.append(f"{a.delay_distribution} (μ={a.mean_delay:.2f})")
        color = ARC_COLORS.get(a.arc_type, "black")
        style = "dashed" if a.is_immediate else "solid"
        lines.append(f'  "{_q(a.source)}" -> "{_q(a.target)}" '
                     f'[label="{_q(chr(10).join(label))}", color="{color}", style={style}];')
    lines.append("}")
    return "\n".join(lines)


def require(cond, msg: str) -> bool:
    """Show *msg* as an info box when *cond* is false; return bool(cond)."""
    if not cond:
        st.info(msg)
    return bool(cond)


# ── Replay: events, layout and payload ───────────────────────────────────────
# The Replay sub-tab animates the event log and one playback replication on the
# mined ERG, on one clock: each case is a dot that moves along the arcs, waits
# in queues and leaves at an end node.  Streamlit reruns the whole script on
# every change, so it cannot move dots 60 times a second.  Python prepares
# everything once (events on ERG nodes, a left-to-right layout, the state-update
# equations) and hands it to one HTML page (REPLAY_PLAYER_HTML, below) that does
# all the moving, so play, pause, scrub and speed never rerun Streamlit.
# Functions here start with rp_ so they cannot clash with the script's variables.

REPLAY_SHARE = 0.2            # default window: this share of the log's time span
MAX_REPLAY_EVENTS = 20000     # most events per source the browser is asked to animate
REPLAY_MARKER = "/*REPLAY_PAYLOAD*/null"
SILENT_TYPES = {"SyntheticStart", "SyntheticEnd"}   # never logged, so never drawn
# Order of events that share a timestamp: ends free servers before starts use them.
SAME_TIME_RANK = {"End Process": 0, "End": 1, "Arrive": 2, "Start Process": 3}
OTHER_RANK = 1
FAMILY_SHORT = {"exponential": "Exp", "lognormal": "LogN", "gamma": "Gamma",
                "weibull": "Weib", "normal": "Norm", "uniform": "Unif",
                "empirical": "Emp", "deterministic": "Det", "triangular": "Tri"}
# Drawing sizes, in pixels.
NODE_R = 18          # node radius
LAYER_GAP = 112      # between the centres of neighbouring columns
FIRST_X = 88         # centre of the first column
ROW_H = 150          # row height
NODE_Y = 92          # centre of a node below the top of its row
BOX_PAD = 14         # between a resource box and its nodes
LABEL_CHARS = 16     # longer node labels are cut; the full name shows on hover
BACK_GAP = 8         # between the channels of arcs that run back
CHAR_W = 6.2         # width of an arc-label character, for spacing the columns
EQUATION = re.compile(r"^\s*(\w+)\s*=\s*(\w+)\s*([+-])\s*(\d+)\s*$")


def rp_clean(value) -> str | None:
    """A resource as text, or None for an empty cell."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value)
    return None if text in ("", "nan") else text


def rp_drawn_nodes(d: dict) -> list[dict]:
    """The ERG's nodes without the synthetic ones (Run, a synthetic End)."""
    return [n for n in d.get("nodes", []) if n.get("event_type") not in SILENT_TYPES]


def rp_equation(text):
    """'QL_x = QL_x + 1' -> ('QL_x', 1); None for any other form of equation."""
    m = EQUATION.match(str(text))
    if not m or m.group(1) != m.group(2):
        return None
    return m.group(1), int(m.group(4)) * (-1 if m.group(3) == "-" else 1)


def rp_times(series: pd.Series) -> pd.Series:
    """Timestamps as numbers.  Dates become seconds from the first event, the
    unit ergminer mines delays in, so the log and the playback share a clock."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    stamps = pd.to_datetime(series, errors="coerce")
    return (stamps - stamps.min()).dt.total_seconds()


def rp_round(value: float) -> float:
    """A window end with two significant digits (199.5 -> 200.0), for the form."""
    if not value > 0:
        return 1.0
    return float(round(value, 1 - int(math.floor(math.log10(value)))))


def rp_order(rows: list[dict], nodes: list[dict]) -> list[dict]:
    """Events by time; at one time: ends, then other events, arrivals, starts.

    Logs sometimes record a start just before the end that freed the server;
    in that order the rebuilt state would show more jobs in service than the
    server has.  The sort is stable, so input order is kept within a group.
    """
    types = {n["name"]: n.get("event_type") for n in nodes}
    return sorted(rows, key=lambda r: (r["t"], SAME_TIME_RANK.get(types[r["node"]], OTHER_RANK)))


def rp_log_events(log: pd.DataFrame, cols: dict, nodes: list[dict]):
    """The log's events on ERG nodes, in replay order, and how many matched no node.

    ERGminer names a node after its activity and, when one activity happens on
    several resources, adds the resource: 'START_SERVICE (System1_M1)'.  Each
    node keeps the activity and resource it came from, so events are looked up
    by that pair, falling back to the activity alone when only one node has it.
    """
    by_pair, by_activity = {}, {}
    for n in nodes:
        activity = str(n.get("original_activity"))
        by_pair[(activity, rp_clean(n.get("resource")))] = n["name"]
        by_activity.setdefault(activity, []).append(n["name"])
    times = rp_times(log[cols["ts"]]).tolist()
    resources = log[cols["res"]].tolist() if cols.get("res") else [None] * len(log)
    rows, unmapped = [], 0
    for t, case, activity, resource in zip(times, log[cols["case"]].tolist(),
                                           log[cols["act"]].tolist(), resources):
        node = by_pair.get((str(activity), rp_clean(resource)))
        if node is None and len(by_activity.get(str(activity), [])) == 1:
            node = by_activity[str(activity)][0]
        if node is None or pd.isna(t):
            unmapped += 1
            continue
        rows.append({"t": float(t), "case": str(case), "node": node})
    return rp_order(rows, nodes), unmapped


def rp_played_events(erg, seed: int, until: float, nodes: list[dict]) -> list[dict]:
    """Every event of one playback run up to *until*, unfinished cases too.

    play_out (and get_event_log) keep only cases that reached an end event, so a
    replay of their output would show arrivals stopping well before the end of
    the run.  The RecordingPlayback trace holds every processed event instead.
    """
    trace, _ = run_recorded_playback(erg, until, seed)
    if trace.empty:
        return []
    drawn = {n["name"] for n in nodes}
    rows = [{"t": float(t), "case": str(c), "node": n}
            for t, c, n in zip(trace["time"], trace["case_id"], trace["node"]) if n in drawn]
    return rp_order(rows, nodes)


def rp_clip(rows: list[dict], end: float) -> list[dict]:
    """Events up to *end*, plus each case's next event after it.

    The next event lets the player move a case that is between two events when
    the window ends, instead of freezing it.  Cases that start later are left out.
    """
    kept, inside, after = [], set(), set()
    for r in rows:
        if r["t"] <= end:
            kept.append(r)
            inside.add(r["case"])
        elif r["case"] in inside and r["case"] not in after:
            after.add(r["case"])
            kept.append(r)
    return kept


def rp_cap(rows: list[dict], end: float, limit: int):
    """At most *limit* events in the window; the window shrinks to fit.
    Returns (rows, window end)."""
    if sum(r["t"] <= end for r in rows) <= limit:
        return rows, end
    new_end = rows[limit - 1]["t"]
    return rp_clip(rows, new_end), new_end


# Layout.  Nodes go in columns from left to right along the case-routing arcs,
# as Graphviz does with rankdir=LR, so the replay reads like the Mining tab's
# graph.  Arcs that close a loop (rework back to an arrival) run back under the
# rows; resource hand-off arcs bow above their nodes; the inter-arrival arc is a
# small loop on top of the arrival node.

def rp_successors(arcs: list[dict]) -> dict:
    """Node name -> the nodes its arcs lead to, in arc order."""
    found = {}
    for a in arcs:
        found.setdefault(a["source"], []).append(a["target"])
    return found


def rp_back_arcs(names: list[str], case_arcs: list[dict], starts: list[str]) -> set:
    """The arcs that close a loop, as {(source, target)}.

    A depth-first walk from the start nodes; an arc to a node that is still on
    the walk's path goes back.  Nodes the walk never reaches start walks of
    their own, in name order, so every node is visited.
    """
    following = rp_successors(case_arcs)
    state, back = {}, set()
    for root in starts + sorted(n for n in names if n not in starts):
        if root in state:
            continue
        state[root] = "open"
        stack = [(root, 0)]
        while stack:
            node, i = stack[-1]
            targets = following.get(node, [])
            if i >= len(targets):
                state[node] = "done"
                stack.pop()
                continue
            stack[-1] = (node, i + 1)
            target = targets[i]
            if state.get(target) == "open":
                back.add((node, target))
            elif target not in state:
                state[target] = "open"
                stack.append((target, 0))
    return back


def rp_layers(names: list[str], forward: list[dict]) -> dict:
    """Each node's column: the longest chain of forward arcs that reaches it."""
    incoming = {n: 0 for n in names}
    for a in forward:
        incoming[a["target"]] += 1
    following = rp_successors(forward)
    layer = {n: 0 for n in names if incoming[n] == 0}
    ready = list(layer)
    while ready:
        node = ready.pop(0)
        for target in following.get(node, []):
            layer[target] = max(layer.get(target, 0), layer[node] + 1)
            incoming[target] -= 1
            if incoming[target] == 0:
                ready.append(target)
    return {n: layer.get(n, 0) for n in names}


def rp_rows(names: list[str], layer: dict, forward: list[dict]) -> dict:
    """Each node's row inside its column.

    Columns are filled left to right.  A node prefers the average row of the
    nodes that lead to it; ties go to the node that leads to more nodes (so the
    main path stays on top), then to the name.  Two nodes never share a row.
    """
    predecessors = {}
    for a in forward:
        predecessors.setdefault(a["target"], []).append(a["source"])
    following = rp_successors(forward)

    def reach(name):
        seen, todo = set(), list(following.get(name, []))
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                todo.extend(following.get(node, []))
        return len(seen)

    descendants = {n: reach(n) for n in names}
    row = {}
    for column in sorted(set(layer.values())):
        keyed = []
        for name in (n for n in names if layer[n] == column):
            before = [row[p] for p in predecessors.get(name, []) if p in row]
            keyed.append((sum(before) / len(before) if before else 0.0, -descendants[name], name))
        free = 0
        for preferred, _, name in sorted(keyed):
            row[name] = max(int(round(preferred)), free)
            free = row[name] + 1
    return row


def rp_capacity(d: dict, busy_var: str) -> int | None:
    """Server capacity, read from the guards ERGminer writes on the arcs into a
    server: 'SB_x < 3' and 'SB_x <= 2' are three servers, 'SB_x == 0' is one."""
    pattern = re.compile(r"(?<!\w)" + re.escape(busy_var) + r"\s*(<=|<|==)\s*(\d+)")
    for a in d.get("arcs", []):
        m = pattern.search(a.get("guard_condition") or "")
        if m:
            n = int(m.group(2))
            if m.group(1) == "<":
                return n
            if m.group(1) == "<=":
                return n + 1
            if n == 0:
                return 1
    return None


def rp_node_resource(node: dict, busy: list[str]) -> str | None:
    """The server pool a node belongs to, for the resource boxes.  Start and end
    events belong to their resource; an arrival to the pool whose queue it fills."""
    if node.get("event_type") in ("Start Process", "End Process"):
        return rp_clean(node.get("resource"))
    if node.get("event_type") == "Arrive":
        for eq in node.get("state_update_equations") or []:
            p = rp_equation(eq)
            if p and p[0].startswith("QL_") and p[1] > 0 and p[0][3:] in busy:
                return p[0][3:]
    return None


def rp_short_guard(guard: str) -> str:
    """'SB_System1_M1 < 2 AND QL_System1_M1 >= 1' -> 'SB<2, QL≥1'."""
    text = re.sub(r"\b(SB|QL)_\w+", r"\1", guard)
    text = text.replace(" AND ", ", ").replace(">=", "≥").replace("<=", "≤").replace("==", "=")
    return text.replace(" ", "").replace(",", ", ")


def rp_arc_label(a: dict) -> str:
    """Delay, guard and branch share of an arc, in a few characters."""
    parts = []
    if not a.get("is_immediate", True):
        family = str(a.get("delay_distribution") or "delay")
        short = FAMILY_SHORT.get(family, family[:4])
        mean = a.get("mean_delay")
        parts.append(f"{short} {mean:.2f}" if isinstance(mean, (int, float)) else short)
    guard = a.get("guard_condition")
    if guard and not str(guard).startswith("p="):
        parts.append(rp_short_guard(str(guard)))
    p = a.get("probability")
    if isinstance(p, (int, float)) and p < 0.999:
        parts.append(f"p {p:.3f}")
    return " · ".join(parts)


def rp_columns(layer: dict, forward: list[dict]) -> list[float]:
    """The x of each column's centre: LAYER_GAP apart, or wider where the labels
    of the arcs between two columns would not fit."""
    count = max(layer.values(), default=0) + 1
    longest = [0] * count
    for a in forward:
        step = layer[a["source"]]
        if layer[a["target"]] == step + 1:
            longest[step] = max(longest[step], len(rp_arc_label(a["arc"])))
    xs = [float(FIRST_X)]
    for step in range(count - 1):
        xs.append(xs[-1] + max(LAYER_GAP, 2 * NODE_R + 24 + longest[step] * CHAR_W))
    return xs


def rp_boxes(shapes: list[dict], d: dict, busy: list[str]) -> list[dict]:
    """A box around each server pool whose nodes sit side by side in one row,
    with its servers and queue in the header.  Pools spread over rows get no
    box; their numbers still show in the chart."""
    variables = {v["name"] for v in d.get("state_variables", [])}
    boxes = []
    for resource in busy:
        members = [s for s in shapes if s["resource"] == resource]
        if not members:
            continue
        layers = sorted(s["layer"] for s in members)
        if len({s["row"] for s in members}) != 1 or layers[-1] - layers[0] != len(layers) - 1:
            continue
        left = min(s["x"] for s in members)
        right = max(s["x"] for s in members)
        queue = "QL_" + resource
        boxes.append({"resource": resource, "x": left - NODE_R - BOX_PAD,
                      "y": members[0]["row"] * ROW_H + 10,
                      "w": right - left + 2 * (NODE_R + BOX_PAD), "h": NODE_Y + NODE_R + 14,
                      "capacity": rp_capacity(d, "SB_" + resource) or 1,
                      "busyVar": "SB_" + resource,
                      "queueVar": queue if queue in variables else None})
    return boxes


def rp_pills(shapes: list[dict], boxes: list[dict], nodes: list[dict]) -> list[dict]:
    """A 'queue N' label under the node that lengthens a queue no box shows."""
    shown = {b["queueVar"] for b in boxes if b["queueVar"]}
    places = {s["name"]: s for s in shapes}
    pills = []
    for n in nodes:
        for eq in n.get("state_update_equations") or []:
            p = rp_equation(eq)
            if p and p[0].startswith("QL_") and p[1] > 0 and p[0] not in shown:
                shown.add(p[0])
                s = places[n["name"]]
                pills.append({"var": p[0], "x": s["x"], "y": s["y"] + NODE_R + 30})
    return pills


def rp_path(start: dict, end: dict, kind: str, channel: float = 0.0, lane: int = 0) -> dict:
    """The SVG path of one arc, and where its label goes."""
    sx, sy, sr = start["x"], start["y"], start["r"]
    ex, ey, er = end["x"], end["y"], end["r"]
    if kind == "interarrival":      # a small loop on top of the node
        edge = sy - sr * 0.87
        return {"d": f"M {sx - sr * 0.5:.1f},{edge:.1f} C {sx - sr * 1.5:.1f},{sy - sr * 3:.1f} "
                     f"{sx + sr * 1.5:.1f},{sy - sr * 3:.1f} {sx + sr * 0.5:.1f},{edge:.1f}",
                "lx": sx + sr * 1.6, "ly": sy - sr * 2.3, "anchor": "start"}
    if kind == "handoff":           # end -> next start on the same server: a bow above
        y, high = sy - sr, sy - sr - 36
        return {"d": f"M {sx:.1f},{y:.1f} C {sx:.1f},{high:.1f} {ex:.1f},{high:.1f} "
                     f"{ex:.1f},{ey - er:.1f}",
                "lx": (sx + ex) / 2, "ly": high + 2}
    if kind == "back":              # out right, along a channel under the rows, up into the target
        out_x, in_x = sx + sr + 10, ex - er - 22 - lane * 7
        return {"d": f"M {sx + sr:.1f},{sy:.1f} L {out_x:.1f},{sy:.1f} L {out_x:.1f},{channel:.1f} "
                     f"L {in_x:.1f},{channel:.1f} L {in_x:.1f},{ey:.1f} L {ex - er:.1f},{ey:.1f}",
                "lx": (out_x + in_x) / 2, "ly": channel - 6}
    if start["row"] == end["row"] and end["layer"] == start["layer"] + 1:   # straight
        x1, x2 = sx + sr, ex - er
        return {"d": f"M {x1:.1f},{sy:.1f} L {x2:.1f},{ey:.1f}", "lx": (x1 + x2) / 2, "ly": sy - 12}
    if start["row"] == end["row"] and end["layer"] > start["layer"] + 1:    # over the nodes between
        y, high = sy - sr, sy - sr - 46
        return {"d": f"M {sx:.1f},{y:.1f} C {sx:.1f},{high:.1f} {ex:.1f},{high:.1f} {ex:.1f},{y:.1f}",
                "lx": (sx + ex) / 2, "ly": high + 8}
    # Between rows: an S-curve, labelled just before the target where it runs level.
    x1, x2 = sx + sr, ex - er
    bend = max((x2 - x1) * 0.5, 30)
    return {"d": f"M {x1:.1f},{sy:.1f} C {x1 + bend:.1f},{sy:.1f} {x2 - bend:.1f},{ey:.1f} "
                 f"{x2:.1f},{ey:.1f}",
            "lx": x2 - 6, "ly": ey - 10, "anchor": "end"}


def rp_layout(d: dict) -> dict:
    """Where every node, arc, label and resource box of one lane is drawn, in pixels."""
    nodes = rp_drawn_nodes(d)
    names = [n["name"] for n in nodes]
    arcs = []
    for a in d.get("arcs", []):
        if a["source"] in names and a["target"] in names:
            kind = "case"
            if a.get("arc_type") == "DF_Res":
                kind = "handoff"
            elif a.get("arc_type") == "InterArrival" or a["source"] == a["target"]:
                kind = "interarrival"
            arcs.append({"source": a["source"], "target": a["target"], "kind": kind, "arc": a})
    case_arcs = [a for a in arcs if a["kind"] == "case"]
    # Where cases enter: the targets of the synthetic start arcs, else nodes with no arc in.
    starts = list(dict.fromkeys(a["target"] for a in d.get("arcs", [])
                                if a.get("arc_type") == "SyntheticStart" and a["target"] in names))
    if not starts:
        has_input = {a["target"] for a in case_arcs}
        starts = [n for n in names if n not in has_input] or names[:1]
    back = rp_back_arcs(names, case_arcs, starts)
    forward = [a for a in case_arcs if (a["source"], a["target"]) not in back]
    layer = rp_layers(names, forward)
    row = rp_rows(names, layer, forward)
    busy = [v["name"][3:] for v in d.get("state_variables", []) if v["name"].startswith("SB_")]
    xs = rp_columns(layer, forward)
    shapes = []
    for n in nodes:
        label = str(n.get("original_activity") or n["name"])
        if len(label) > LABEL_CHARS:
            label = label[:LABEL_CHARS - 1] + "…"
        shapes.append({"name": n["name"], "label": label, "x": xs[layer[n["name"]]],
                       "y": row[n["name"]] * ROW_H + NODE_Y, "r": NODE_R,
                       "layer": layer[n["name"]], "row": row[n["name"]],
                       "type": n.get("event_type"), "resource": rp_node_resource(n, busy)})
    boxes = rp_boxes(shapes, d, busy)
    places = {s["name"]: s for s in shapes}
    rows = max((s["row"] for s in shapes), default=0) + 1
    channel = (rows - 1) * ROW_H + NODE_Y + NODE_R + 44
    arc_shapes, lane = [], 0
    for a in arcs:
        kind = a["kind"]
        if kind == "case" and (a["source"], a["target"]) in back:
            kind = "back"
        path = rp_path(places[a["source"]], places[a["target"]], kind,
                       channel + lane * BACK_GAP, lane)
        if kind == "back":
            lane += 1
        arc_shapes.append({"source": a["source"], "target": a["target"], "kind": kind,
                           "delayed": not a["arc"].get("is_immediate", True), "d": path["d"],
                           "label": rp_arc_label(a["arc"]), "lx": round(path["lx"], 1),
                           "ly": round(path["ly"], 1), "anchor": path.get("anchor", "middle")})
    return {"width": int(xs[-1] + NODE_R + 64),
            "height": int(channel + (lane * BACK_GAP + 12 if lane else 16)),
            "nodes": shapes, "arcs": arc_shapes, "boxes": boxes,
            "pills": rp_pills(shapes, boxes, nodes)}


def rp_compact(rows: list[dict], index: dict) -> dict:
    """Events as [time, case number, node number] triples, which keeps the page small."""
    cases = {}
    events = [[round(r["t"], 6), cases.setdefault(r["case"], len(cases)), index[r["node"]]]
              for r in rows]
    return {"events": events, "cases": len(cases)}


def replay_payload(log: pd.DataFrame, cols: dict, erg, replication: int, seed: int,
                   window_end: float) -> dict:
    """Everything the player needs for one replay, as a JSON-ready dict.

    Replication k uses seed + k - 1, exactly as play_out numbers its runs, so
    replication k here is run k of the Conformance tab with the same base seed.
    ``notes`` holds sentences to show above the player.
    """
    d = erg.to_dict()
    nodes = rp_drawn_nodes(d)
    drawing = rp_layout(d)
    index = {s["name"]: i for i, s in enumerate(drawing["nodes"])}
    run_seed = seed + replication - 1
    from_log, unmapped = rp_log_events(log, cols, nodes)
    played = rp_played_events(erg, run_seed, window_end * 1.5 + 1.0, nodes)
    notes = []
    if unmapped:
        notes.append(f"{unmapped:,} log events matched no node of the ERG and are left out.")
    end, sources = window_end, {}
    for key, rows in (("log", from_log), ("playback", played)):
        sources[key], cut_end = rp_cap(rp_clip(rows, window_end), window_end, MAX_REPLAY_EVENTS)
        end = min(end, cut_end)
    if end < window_end:
        notes.append(f"The replay stops at {end:,.2f}, after {MAX_REPLAY_EVENTS:,} events, "
                     "to keep the page fast.")
    end_nodes = list(dict.fromkeys(list(d.get("end_events") or []) +
                                   [s["name"] for s in drawing["nodes"] if s["type"] == "End"]))
    equations = {n["name"]: [list(p) for p in map(rp_equation, n.get("state_update_equations") or [])
                             if p]
                 for n in nodes}
    return {"windowEnd": end, "replication": replication, "seed": run_seed, "layout": drawing,
            "endNodes": end_nodes, "equations": equations,
            "variables": [v["name"] for v in d.get("state_variables", [])],
            "log": rp_compact(rp_clip(sources["log"], end), index),
            "playback": rp_compact(rp_clip(sources["playback"], end), index),
            "notes": notes}


def replay_page(payload: dict) -> str:
    """The player page with the payload in place of its marker.

    Activity and resource names come from uploaded files, so '<', '>' and '&'
    are written as \\u escapes: a name such as '</script>' cannot end the page's
    script block.  json.dumps already escapes every other non-ASCII character.
    """
    text = json.dumps(payload, separators=(",", ":"))
    text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return REPLAY_PLAYER_HTML.replace(REPLAY_MARKER, text, 1)


def replay_height(payload: dict) -> int:
    """Height of the player in the page, in pixels: controls, two lanes, chart."""
    return int(96 + 2 * (payload["layout"]["height"] + 56) + 300)


def embed_page(page: str, height: int) -> None:
    """Show a self-contained HTML page, scripts included, on old and new Streamlit."""
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:   # Streamlit before st.iframe
        import streamlit.components.v1 as components
        components.html(page, height=height, scrolling=True)


# ── Replay: the player page ──────────────────────────────────────────────────
# Runs in the browser, inside an iframe.  replay_page() puts the payload where
# the REPLAY_PAYLOAD marker is.  Text from the log (activity and resource names)
# is only ever set with textContent, never as HTML.
#   prepare()      per source, once: event times, every state variable after
#                  every event, each case's events, which node/arc fired when
#   drawLane()     one lane's SVG, once: resource boxes, arcs, labels, nodes
#   updateLane()   each frame: node counts and glow, arc glow, servers, queues
#   placeTokens()  each frame: each case moving along a delayed arc, waiting on
#                  an immediate arc (a queue), on a node, or fading after an end
#   drawChart()    one state variable for both sources, with a time cursor
#   tick()         plays the window in 60 s at 1x, and loops; respects
#                  prefers-reduced-motion (does not start playing by itself)
REPLAY_PLAYER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ERG replay</title>
<style>
  :root { --maroon: #6B0F2E; --gold: #F2B84B; --ink: #191919; --muted: #4A4F57; --line: #E3E3E3; }
  body { margin: 0; font-family: "Source Sans 3", "Source Sans Pro", system-ui, sans-serif; color: var(--ink); font-size: 14px; background: #FFFFFF; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; border: 1px solid var(--line); border-radius: 10px; padding: 8px 12px; background: #FAFAFA; }
  .buttons { display: flex; gap: 6px; }
  button { font-family: inherit; cursor: pointer; }
  .icon { width: 40px; height: 40px; border: 1px solid #D5D5D5; border-radius: 8px; background: #FFFFFF; display: flex; align-items: center; justify-content: center; }
  .icon.play { width: 48px; border: 0; background: var(--maroon); }
  .icon:focus-visible, .pill:focus-visible { outline: 2px solid var(--maroon); outline-offset: 2px; }
  .speeds { display: flex; align-items: center; gap: 4px; font-size: 13px; color: var(--muted); }
  .pill { height: 30px; min-width: 40px; border-radius: 999px; border: 1px solid #D5D5D5; background: #FFFFFF; color: var(--ink); font-weight: 600; font-size: 13px; }
  .pill[aria-pressed="true"] { background: var(--maroon); border-color: var(--maroon); color: #FFFFFF; }
  input[type=range] { accent-color: var(--maroon); flex: 1 1 200px; min-width: 140px; }
  .clock { font-family: "Source Code Pro", ui-monospace, monospace; font-weight: 600; white-space: nowrap; }
  .clock span { color: #5F6368; font-weight: 400; }
  .toggles { display: flex; gap: 14px; font-size: 13px; color: var(--ink); }
  .toggles label { display: flex; align-items: center; gap: 6px; }
  .toggles input { accent-color: var(--maroon); width: 15px; height: 15px; }
  section { border: 1px solid var(--line); border-radius: 12px; padding: 8px 10px 4px; margin-top: 10px; }
  .head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 4px 16px; padding: 0 4px 4px; }
  .title { display: flex; align-items: baseline; gap: 8px; }
  .title b { font-size: 16px; }
  .title .sub { color: #5F6368; font-size: 13px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .counts { display: flex; gap: 16px; font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .counts b { color: var(--ink); }
  .scroll { overflow-x: auto; }
  svg text { font-family: "Source Sans 3", "Source Sans Pro", system-ui, sans-serif; }
  .arc-label { font-family: "Source Code Pro", ui-monospace, monospace !important; font-size: 10px; fill: var(--muted); paint-order: stroke; stroke: #FFFFFF; stroke-width: 3px; stroke-linejoin: round; }
  .node-label { font-size: 10.5px; font-weight: 600; fill: var(--muted); }
  .node-count { font-size: 10.5px; font-weight: 700; fill: var(--ink); font-variant-numeric: tabular-nums; }
  .box-name { font-size: 11.5px; font-weight: 700; fill: var(--ink); }
  .box-sub { font-size: 11px; fill: #5F6368; }
  .queue { font-size: 11px; font-weight: 600; fill: var(--maroon); }
  .more { font-size: 10px; font-weight: 700; fill: #3C4043; }
  .chart-head select { font-family: inherit; font-size: 13px; height: 28px; border: 1px solid #D5D5D5; border-radius: 6px; }
  .note { color: #5F6368; font-size: 13px; padding: 6px 4px; }
</style>
</head>
<body>
<div class="bar" role="group" aria-label="Replay controls">
  <div class="buttons">
    <button class="icon" id="restart" aria-label="Back to the start"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#191919" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5v14"></path><path d="M19 5 9 12l10 7z"></path></svg></button>
    <button class="icon" id="back" aria-label="Previous event"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#191919" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 6l-6 6 6 6"></path></svg></button>
    <button class="icon play" id="play" aria-label="Play"></button>
    <button class="icon" id="forward" aria-label="Next event"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#191919" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l6 6-6 6"></path></svg></button>
  </div>
  <div class="speeds" role="group" aria-label="Speed" id="speeds"><span>Speed</span></div>
  <input type="range" id="slider" min="0" max="1" step="0.001" value="0" aria-label="Replay time">
  <div class="clock" id="clock"></div>
  <div class="toggles">
    <label><input type="checkbox" id="labels" checked>Guards and delays</label>
    <label><input type="checkbox" id="handoffs">Server hand-offs</label>
  </div>
</div>
<section id="lane-log"></section>
<section id="lane-playback"></section>
<section id="chart"></section>

<script>
var PAYLOAD = /*REPLAY_PAYLOAD*/null;

var SVG = 'http://www.w3.org/2000/svg';
var COLORS = { log: '#4F6FAE', playback: '#B06A12' };
var MAROON = '#6B0F2E';
var GOLD = '#F2B84B';
var ARC_GREY = '#A3A8B0';
var SPEEDS = [1, 2, 5, 10];        // times the base rate
var SECONDS_AT_1X = 60;            // the whole window plays in a minute at 1x
var FADE_SECONDS = 0.4;            // how long a leaving case stays visible, at any speed

var view = { t: 0, playing: false, speed: 2, last: null, labels: true, handoffs: false, variable: null };
var lanes = {};
var stepTimes = [];

// ── Small helpers ───────────────────────────────────────────────────────────

function make(name, attributes, parent) {
  var element = document.createElementNS(SVG, name);
  for (var key in attributes) {
    element.setAttribute(key, attributes[key]);
  }
  if (parent) {
    parent.appendChild(element);
  }
  return element;
}

function html(tag, className, parent, text) {
  var element = document.createElement(tag);
  if (className) {
    element.className = className;
  }
  if (text !== undefined) {
    element.textContent = text;
  }
  if (parent) {
    parent.appendChild(element);
  }
  return element;
}

// Index of the first element of a sorted array greater than x.
function upper(values, x) {
  var low = 0;
  var high = values.length;
  while (low < high) {
    var middle = (low + high) >> 1;
    if (values[middle] <= x) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

// A colour between a and b (hex), h from 0 to 1.
function mix(a, b, h) {
  var out = [];
  for (var i = 0; i < 3; i++) {
    var from = parseInt(a.substr(1 + 2 * i, 2), 16);
    var to = parseInt(b.substr(1 + 2 * i, 2), 16);
    out.push(Math.round(from + (to - from) * h));
  }
  return 'rgb(' + out.join(',') + ')';
}

function rate() {
  return (PAYLOAD.windowEnd / SECONDS_AT_1X) * view.speed;
}

function format(value) {
  if (PAYLOAD.windowEnd >= 1000) {
    return value.toFixed(0);
  }
  return value.toFixed(1);
}

// ── What happened when, for one source ──────────────────────────────────────

function prepare(key) {
  var nodes = PAYLOAD.layout.nodes;
  var events = PAYLOAD[key].events;
  var variables = PAYLOAD.variables;
  var variableIndex = {};
  for (var v = 0; v < variables.length; v++) {
    variableIndex[variables[v]] = v;
  }
  var changes = [];
  for (var n = 0; n < nodes.length; n++) {
    var list = [];
    var equations = PAYLOAD.equations[nodes[n].name] || [];
    for (var e = 0; e < equations.length; e++) {
      if (variableIndex[equations[e][0]] !== undefined) {
        list.push([variableIndex[equations[e][0]], equations[e][1]]);
      }
    }
    changes.push(list);
  }
  var isEnd = [];
  for (n = 0; n < nodes.length; n++) {
    isEnd.push(PAYLOAD.endNodes.indexOf(nodes[n].name) >= 0);
  }

  var times = [];
  var values = [];
  for (v = 0; v < variables.length; v++) {
    values.push(new Float64Array(events.length));
  }
  var current = new Float64Array(variables.length);
  var cases = [];
  var byNode = [];
  for (n = 0; n < nodes.length; n++) {
    byNode.push([]);
  }
  var byArc = {};
  var starts = [];
  var finishes = [];

  for (var i = 0; i < events.length; i++) {
    var event = events[i];
    var node = event[2];
    times.push(event[0]);
    for (var c = 0; c < changes[node].length; c++) {
      current[changes[node][c][0]] += changes[node][c][1];
    }
    for (v = 0; v < variables.length; v++) {
      values[v][i] = current[v];
    }
    byNode[node].push(i);
    var caseNumber = event[1];
    if (!cases[caseNumber]) {
      cases[caseNumber] = [];
      starts.push(event[0]);
      fire(byArc, node + '|' + node, i);            // the inter-arrival arc, if drawn
    } else {
      var previous = events[cases[caseNumber][cases[caseNumber].length - 1]][2];
      fire(byArc, previous + '|' + node, i);
    }
    cases[caseNumber].push(i);
    if (isEnd[node]) {
      finishes.push(event[0]);
    }
  }
  markHandoffs(events, nodes, byArc);
  for (var arcKey in byArc) {
    byArc[arcKey].sort(function (a, b) { return a - b; });
  }
  finishes.sort(function (a, b) { return a - b; });
  return { key: key, events: events, times: times, values: values, cases: cases,
           byNode: byNode, byArc: byArc, starts: starts, finishes: finishes, isEnd: isEnd };
}

function fire(byArc, arcKey, index) {
  if (!byArc[arcKey]) {
    byArc[arcKey] = [];
  }
  byArc[arcKey].push(index);
}

// A start that happens at the instant another case's end frees the same server.
function markHandoffs(events, nodes, byArc) {
  for (var i = 0; i < events.length; i++) {
    var start = nodes[events[i][2]];
    if (start.type !== 'Start Process') {
      continue;
    }
    for (var j = i - 1; j >= 0 && events[j][0] === events[i][0]; j--) {
      var end = nodes[events[j][2]];
      if (end.type === 'End Process' && end.resource === start.resource && events[j][1] !== events[i][1]) {
        fire(byArc, events[j][2] + '|' + events[i][2], i);
        break;
      }
    }
  }
}

// ── Drawing one lane ────────────────────────────────────────────────────────

function drawLane(key, title, subtitle) {
  var section = document.getElementById('lane-' + key);
  var head = html('div', 'head', section);
  var left = html('div', 'title', head);
  var dot = html('span', 'dot', left);
  dot.style.background = COLORS[key];
  html('b', '', left, title);
  html('span', 'sub', left, subtitle);
  var counts = html('div', 'counts', head);
  var readouts = {};
  var parts = [['wip', 'in system'], ['done', 'finished'], ['events', 'events']];
  for (var p = 0; p < parts.length; p++) {
    var span = html('span', '', counts, parts[p][1] + ' ');
    readouts[parts[p][0]] = html('b', '', span, '0');
  }
  var scroll = html('div', 'scroll', section);
  var layout = PAYLOAD.layout;
  var svg = make('svg', { width: layout.width, height: layout.height,
                          viewBox: '0 0 ' + layout.width + ' ' + layout.height,
                          role: 'img', 'aria-label': title + ' replayed on the mined ERG' }, scroll);
  svg.style.maxWidth = '100%';
  svg.style.height = 'auto';
  var defs = make('defs', {}, svg);
  arrowHead(defs, 'cool-' + key, ARC_GREY);
  arrowHead(defs, 'hot-' + key, MAROON);

  var boxes = [];
  for (var b = 0; b < layout.boxes.length; b++) {
    boxes.push(drawBox(svg, layout.boxes[b], key));
  }
  var arcs = [];
  for (var a = 0; a < layout.arcs.length; a++) {
    arcs.push(drawArc(svg, layout.arcs[a], key));
  }
  var nodes = [];
  for (var n = 0; n < layout.nodes.length; n++) {
    nodes.push(drawNode(svg, layout.nodes[n]));
  }
  var pills = [];
  for (var q = 0; q < layout.pills.length; q++) {
    var pill = make('text', { x: layout.pills[q].x, y: layout.pills[q].y, 'text-anchor': 'middle', 'class': 'queue' }, svg);
    pills.push({ shape: layout.pills[q], text: pill });
  }
  var tokenLayer = make('g', {}, svg);
  var moreLayer = make('g', {}, svg);
  return { key: key, svg: svg, data: prepare(key), boxes: boxes, arcs: arcs, nodes: nodes, pills: pills,
           tokenLayer: tokenLayer, tokens: [], moreLayer: moreLayer, mores: [], readouts: readouts };
}

function arrowHead(defs, id, color) {
  var marker = make('marker', { id: id, viewBox: '0 0 10 10', refX: '8.5', refY: '5',
                                markerWidth: '6', markerHeight: '6', orient: 'auto-start-reverse' }, defs);
  make('path', { d: 'M0,0 L10,5 L0,10 z', fill: color }, marker);
}

function drawBox(svg, box, key) {
  make('rect', { x: box.x, y: box.y, width: box.w, height: box.h, rx: 10,
                 fill: '#FBF8F9', stroke: '#E6D8DD' }, svg);
  var y = box.y + 18;
  var name = make('text', { x: box.x + 10, y: y, 'class': 'box-name' }, svg);
  name.textContent = box.resource;
  var width = box.resource.length * 6.6 + 16;
  var servers = make('text', { x: box.x + 10 + width, y: y, 'class': 'box-sub' }, svg);
  servers.textContent = box.capacity === 1 ? '1 server' : box.capacity + ' servers';
  var x = box.x + 10 + width + (servers.textContent.length * 5.4) + 8;
  var slots = [];
  var shown = Math.min(box.capacity, 6);
  for (var s = 0; s < shown; s++) {
    slots.push(make('circle', { cx: x + s * 12 + 5, cy: y - 4, r: 4.5, fill: '#FFFFFF',
                                stroke: '#8A8F98', 'stroke-width': 1.3 }, svg));
  }
  var busyText = null;
  if (box.capacity > 6) {
    busyText = make('text', { x: x + shown * 12 + 4, y: y, 'class': 'box-sub' }, svg);
  }
  var queue = null;
  if (box.queueVar) {
    queue = make('text', { x: box.x + box.w - 10, y: y, 'text-anchor': 'end', 'class': 'queue' }, svg);
  }
  return { box: box, slots: slots, busyText: busyText, queue: queue, color: COLORS[key] };
}

function drawArc(svg, shape, key) {
  var path = make('path', { d: shape.d, fill: 'none', stroke: ARC_GREY, 'stroke-width': 1.5,
                            'marker-end': 'url(#cool-' + key + ')' }, svg);
  if (shape.kind === 'handoff') {
    path.setAttribute('stroke-dasharray', '5 4');
  }
  if (shape.kind === 'interarrival') {
    path.setAttribute('stroke-dasharray', '2 3');
  }
  var label = null;
  if (shape.label) {
    label = make('text', { x: shape.lx, y: shape.ly, 'text-anchor': shape.anchor, 'class': 'arc-label' }, svg);
    label.textContent = shape.label;
  }
  return { shape: shape, path: path, label: label, length: path.getTotalLength(), key: key };
}

function drawNode(svg, shape) {
  var group = make('g', {}, svg);
  var title = make('title', {}, group);
  title.textContent = shape.name;
  var circle = make('circle', { cx: shape.x, cy: shape.y, r: shape.r, fill: '#FFFFFF',
                                stroke: '#8A8F98', 'stroke-width': 1.5 }, group);
  var count = make('text', { x: shape.x, y: shape.y + 3.8, 'text-anchor': 'middle', 'class': 'node-count' }, group);
  count.textContent = '0';
  var label = make('text', { x: shape.x, y: shape.y + shape.r + 14, 'text-anchor': 'middle', 'class': 'node-label' }, group);
  label.textContent = shape.label;
  return { shape: shape, circle: circle, count: count };
}

// ── One frame of one lane ───────────────────────────────────────────────────

function heatOf(lane, indices, last, t, span) {
  if (!indices) {
    return 0;
  }
  var k = upper(indices, last) - 1;
  if (k < 0) {
    return 0;
  }
  var age = t - lane.data.times[indices[k]];
  if (age >= span) {
    return 0;
  }
  return 1 - age / span;
}

function updateLane(lane, t) {
  var data = lane.data;
  var last = upper(data.times, t) - 1;
  var span = Math.max(rate() * 0.35, 1e-9);   // how long a node or arc glows after firing
  var variables = PAYLOAD.variables;

  for (var n = 0; n < lane.nodes.length; n++) {
    var node = lane.nodes[n];
    var indices = data.byNode[n];
    var heat = heatOf(lane, indices, last, t, span);
    node.count.textContent = upper(indices, last);
    node.circle.setAttribute('fill', heat > 0 ? mix('#FFFFFF', GOLD, Math.min(1, heat * 1.4)) : '#FFFFFF');
    node.circle.setAttribute('stroke', heat > 0.35 ? MAROON : '#8A8F98');
    node.circle.setAttribute('stroke-width', 1.5 + heat);
  }

  var nodeIndex = nodeNumbers();
  for (var a = 0; a < lane.arcs.length; a++) {
    var arc = lane.arcs[a];
    var hidden = arc.shape.kind === 'handoff' && !view.handoffs;
    arc.path.style.display = hidden ? 'none' : '';
    if (arc.label) {
      arc.label.style.display = hidden || !view.labels ? 'none' : '';
    }
    var arcKey = nodeIndex[arc.shape.source] + '|' + nodeIndex[arc.shape.target];
    var h = hidden ? 0 : heatOf(lane, data.byArc[arcKey], last, t, span);
    arc.path.setAttribute('stroke', h > 0 ? mix(ARC_GREY, MAROON, Math.min(1, h * 1.6)) : ARC_GREY);
    arc.path.setAttribute('stroke-width', 1.5 + 1.2 * h);
    arc.path.setAttribute('marker-end', 'url(#' + (h > 0.5 ? 'hot-' : 'cool-') + lane.key + ')');
  }

  var stateNow = {};
  for (var v = 0; v < variables.length; v++) {
    stateNow[variables[v]] = last >= 0 ? data.values[v][last] : 0;
  }
  for (var b = 0; b < lane.boxes.length; b++) {
    var box = lane.boxes[b];
    var busy = stateNow[box.box.busyVar] || 0;
    for (var s = 0; s < box.slots.length; s++) {
      var used = s < busy;
      box.slots[s].setAttribute('fill', used ? box.color : '#FFFFFF');
      box.slots[s].setAttribute('stroke', used ? box.color : '#8A8F98');
    }
    if (box.busyText) {
      box.busyText.textContent = busy + ' busy';
    }
    if (box.queue) {
      box.queue.textContent = 'queue ' + (stateNow[box.box.queueVar] || 0);
    }
  }
  for (var q = 0; q < lane.pills.length; q++) {
    lane.pills[q].text.textContent = 'queue ' + (stateNow[lane.pills[q].shape.var] || 0);
  }

  placeTokens(lane, t, last);

  var started = upper(data.starts, t);
  var done = upper(data.finishes, t);
  lane.readouts.wip.textContent = started - done;
  lane.readouts.done.textContent = done;
  lane.readouts.events.textContent = last + 1;
}

var cachedNodeNumbers = null;
function nodeNumbers() {
  if (!cachedNodeNumbers) {
    cachedNodeNumbers = {};
    for (var n = 0; n < PAYLOAD.layout.nodes.length; n++) {
      cachedNodeNumbers[PAYLOAD.layout.nodes[n].name] = n;
    }
  }
  return cachedNodeNumbers;
}

function arcsByKey(lane) {
  if (!lane.arcByKey) {
    lane.arcByKey = {};
    var numbers = nodeNumbers();
    for (var a = 0; a < lane.arcs.length; a++) {
      var shape = lane.arcs[a].shape;
      if (shape.kind === 'case' || shape.kind === 'back') {
        lane.arcByKey[numbers[shape.source] + '|' + numbers[shape.target]] = lane.arcs[a];
      }
    }
  }
  return lane.arcByKey;
}

// Where every case is at time t: moving along a delayed arc, waiting on an
// immediate arc (a queue), resting on a node, or just leaving an end node.
function placeTokens(lane, t, last) {
  var data = lane.data;
  var arcs = arcsByKey(lane);
  var shapes = PAYLOAD.layout.nodes;
  var moving = {};
  var waiting = {};
  var resting = {};
  var leaving = [];
  var fade = FADE_SECONDS * rate();
  for (var c = 0; c < data.cases.length; c++) {
    var list = data.cases[c];
    if (!list || list[0] > last) {
      continue;
    }
    var j = upper(list, last) - 1;
    var here = data.events[list[j]];
    var node = here[2];
    if (data.isEnd[node]) {
      if (t - here[0] < fade) {
        leaving.push({ node: node, opacity: 1 - (t - here[0]) / fade });
      }
      continue;
    }
    if (j + 1 < list.length) {
      var next = data.events[list[j + 1]];
      var arc = arcs[node + '|' + next[2]];
      if (arc && arc.shape.delayed) {
        var gap = next[0] - here[0];
        add(moving, arc, { at: here[0], frac: gap > 0 ? (t - here[0]) / gap : 1 });
        continue;
      }
      if (arc) {
        add(waiting, arc, { at: here[0], frac: 0 });
        continue;
      }
    }
    add(resting, { id: node }, { at: here[0] });
  }

  var used = 0;
  var color = COLORS[lane.key];
  for (var id in moving) {
    var group = moving[id];
    group.items.sort(byArrival);
    for (var k = 0; k < group.items.length; k++) {
      var offset = (k - (group.items.length - 1) / 2) * 8;
      var point = pointOn(group.arc, group.items[k].frac * group.arc.length, offset);
      used = token(lane, used, point.x, point.y, color, 1);
    }
  }
  var mores = 0;
  for (id in waiting) {
    group = waiting[id];
    group.items.sort(byArrival);
    var room = Math.max(1, Math.floor((group.arc.length - 14) / 10));
    for (k = 0; k < group.items.length && k < room; k++) {
      point = pointOn(group.arc, group.arc.length - 7 - k * 10, 0);
      used = token(lane, used, point.x, point.y, color, 1);
    }
    if (group.items.length > room) {
      var start = pointOn(group.arc, 6, 0);
      mores = more(lane, mores, start.x + 6, start.y + 15, '+' + (group.items.length - room));
    }
  }
  for (id in resting) {
    group = resting[id];
    var shape = shapes[group.arc.id];
    for (k = 0; k < group.items.length && k < 8; k++) {
      var angle = -Math.PI / 4 + k * 0.6;
      used = token(lane, used, shape.x + Math.cos(angle) * shape.r, shape.y + Math.sin(angle) * shape.r, color, 1);
    }
  }
  for (k = 0; k < leaving.length; k++) {
    shape = shapes[leaving[k].node];
    used = token(lane, used, shape.x + shape.r + 8, shape.y, color, leaving[k].opacity);
  }
  hideFrom(lane.tokens, used);
  hideFrom(lane.mores, mores);
}

function add(groups, arc, item) {
  var id = arc.shape ? arc.shape.source + '|' + arc.shape.target : arc.id;
  if (!groups[id]) {
    groups[id] = { arc: arc, items: [] };
  }
  groups[id].items.push(item);
}

function byArrival(a, b) {
  return a.at - b.at;
}

// A point on an arc, moved sideways by offset pixels.
function pointOn(arc, distance, offset) {
  var d = isFinite(distance) ? Math.max(0, Math.min(arc.length, distance)) : 0;
  var p = arc.path.getPointAtLength(d);
  if (!offset) {
    return { x: p.x, y: p.y };
  }
  var q = arc.path.getPointAtLength(Math.min(arc.length, d + 1));
  var r = arc.path.getPointAtLength(Math.max(0, d - 1));
  var dx = q.x - r.x;
  var dy = q.y - r.y;
  var size = Math.sqrt(dx * dx + dy * dy) || 1;
  return { x: p.x - (dy / size) * offset, y: p.y + (dx / size) * offset };
}

function token(lane, used, x, y, color, opacity) {
  if (used >= lane.tokens.length) {
    lane.tokens.push(make('circle', { r: 4.6, stroke: '#FFFFFF', 'stroke-width': 1.5 }, lane.tokenLayer));
  }
  var circle = lane.tokens[used];
  circle.setAttribute('cx', x.toFixed(1));
  circle.setAttribute('cy', y.toFixed(1));
  circle.setAttribute('fill', color);
  circle.setAttribute('opacity', opacity.toFixed(2));
  circle.style.display = '';
  return used + 1;
}

function more(lane, used, x, y, text) {
  if (used >= lane.mores.length) {
    lane.mores.push(make('text', { 'text-anchor': 'start', 'class': 'more' }, lane.moreLayer));
  }
  var label = lane.mores[used];
  label.setAttribute('x', x.toFixed(1));
  label.setAttribute('y', y.toFixed(1));
  label.textContent = text;
  label.style.display = '';
  return used + 1;
}

function hideFrom(list, start) {
  for (var i = start; i < list.length; i++) {
    list[i].style.display = 'none';
  }
}

// ── The state-variable chart ────────────────────────────────────────────────

var chart = {};

function drawChart() {
  var section = document.getElementById('chart');
  var head = html('div', 'head chart-head', section);
  var left = html('div', 'title', head);
  html('b', '', left, 'State variable over time');
  var select = html('select', '', left);
  select.setAttribute('aria-label', 'State variable');
  var legend = html('div', 'counts', head);
  chart.values = {};
  var keys = ['log', 'playback'];
  var names = { log: 'event log', playback: 'playback' };
  for (var k = 0; k < keys.length; k++) {
    var item = html('span', '', legend);
    var swatch = html('span', 'dot', item);
    swatch.style.background = COLORS[keys[k]];
    swatch.style.marginRight = '6px';
    item.appendChild(document.createTextNode(names[keys[k]] + ' '));
    chart.values[keys[k]] = html('b', '', item, '0');
  }
  var variables = PAYLOAD.variables;
  if (!variables.length) {
    html('div', 'note', section, 'This model has no state variables to chart.');
    return;
  }
  for (var v = 0; v < variables.length; v++) {
    var option = html('option', '', select, variables[v]);
    option.value = variables[v];
  }
  view.variable = busiestQueue();
  select.value = view.variable;
  select.addEventListener('change', function () {
    view.variable = select.value;
    drawSeries();
    render();
  });
  chart.svg = make('svg', { viewBox: '0 0 1000 190', width: '100%', role: 'img',
                            'aria-label': 'State variable over time, event log and playback' }, section);
  chart.grid = make('g', {}, chart.svg);
  chart.lines = {};
  for (k = 0; k < keys.length; k++) {
    chart.lines[keys[k]] = make('polyline', { fill: 'none', stroke: COLORS[keys[k]], 'stroke-width': 2,
                                              'stroke-linejoin': 'round' }, chart.svg);
  }
  chart.cursor = make('line', { y1: 8, y2: 160, stroke: '#191919', 'stroke-width': 1.2,
                                'stroke-dasharray': '3 3' }, chart.svg);
  drawSeries();
}

function busiestQueue() {
  var best = PAYLOAD.variables[0];
  var bestValue = -1;
  var data = lanes.log.data;
  for (var v = 0; v < PAYLOAD.variables.length; v++) {
    if (PAYLOAD.variables[v].indexOf('QL_') !== 0) {
      continue;
    }
    var top = 0;
    for (var i = 0; i < data.values[v].length; i++) {
      top = Math.max(top, data.values[v][i]);
    }
    if (top > bestValue) {
      bestValue = top;
      best = PAYLOAD.variables[v];
    }
  }
  return best;
}

// The value after the last event at each timestamp: a queue that grows and
// shrinks within one instant (an arrival that starts at once) is not drawn.
function seriesOf(lane, variable) {
  var v = PAYLOAD.variables.indexOf(variable);
  var times = [0];
  var values = [0];
  var data = lane.data;
  for (var i = 0; i < data.times.length; i++) {
    if (data.times[i] > PAYLOAD.windowEnd) {
      break;
    }
    var lastAtThisTime = i + 1 >= data.times.length || data.times[i + 1] !== data.times[i];
    if (lastAtThisTime && data.values[v][i] !== values[values.length - 1]) {
      times.push(data.times[i]);
      values.push(data.values[v][i]);
    }
  }
  return { times: times, values: values };
}

// A round top for the axis and a step of 1, 2 or 5 times a power of ten.
function niceScale(value) {
  var rough = Math.max(value, 1) / 5;
  var power = Math.pow(10, Math.floor(Math.log10(rough)));
  var step = power;
  if (rough > 5 * power) {
    step = 10 * power;
  } else if (rough > 2 * power) {
    step = 5 * power;
  } else if (rough > power) {
    step = 2 * power;
  }
  step = Math.max(step, 1);
  return { top: Math.ceil(Math.max(value, 1) / step) * step, step: step };
}

function drawSeries() {
  var log = seriesOf(lanes.log, view.variable);
  var played = seriesOf(lanes.playback, view.variable);
  var scale = niceScale(Math.max(Math.max.apply(null, log.values), Math.max.apply(null, played.values)));
  var top = scale.top;
  chart.series = { log: log, playback: played };
  chart.x = function (t) { return 48 + (t / PAYLOAD.windowEnd) * 940; };
  chart.y = function (value) { return 160 - (value / top) * 150; };
  while (chart.grid.firstChild) {
    chart.grid.removeChild(chart.grid.firstChild);
  }
  for (var value = 0; value <= top; value += scale.step) {
    var y = chart.y(value);
    make('line', { x1: 48, x2: 988, y1: y, y2: y, stroke: '#ECECEC' }, chart.grid);
    var label = make('text', { x: 40, y: y + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#5F6368' }, chart.grid);
    label.textContent = value;
  }
  for (var g = 0; g <= 4; g++) {
    var t = (PAYLOAD.windowEnd / 4) * g;
    var tick = make('text', { x: chart.x(t), y: 178, 'text-anchor': 'middle', 'font-size': 11, fill: '#5F6368' }, chart.grid);
    tick.textContent = format(t);
  }
  chart.lines.log.setAttribute('points', stepPoints(log));
  chart.lines.playback.setAttribute('points', stepPoints(played));
}

function stepPoints(series) {
  var points = [];
  var previous = series.values[0];
  points.push(chart.x(0).toFixed(1) + ',' + chart.y(previous).toFixed(1));
  for (var i = 1; i < series.times.length; i++) {
    var x = chart.x(series.times[i]).toFixed(1);
    points.push(x + ',' + chart.y(previous).toFixed(1));
    points.push(x + ',' + chart.y(series.values[i]).toFixed(1));
    previous = series.values[i];
  }
  points.push(chart.x(PAYLOAD.windowEnd).toFixed(1) + ',' + chart.y(previous).toFixed(1));
  return points.join(' ');
}

function updateChart(t) {
  if (!chart.svg) {
    return;
  }
  var x = chart.x(t).toFixed(1);
  chart.cursor.setAttribute('x1', x);
  chart.cursor.setAttribute('x2', x);
  var keys = ['log', 'playback'];
  for (var k = 0; k < keys.length; k++) {
    var series = chart.series[keys[k]];
    chart.values[keys[k]].textContent = series.values[upper(series.times, t) - 1];
  }
}

// ── Controls and the clock ──────────────────────────────────────────────────

function render() {
  updateLane(lanes.log, view.t);
  updateLane(lanes.playback, view.t);
  updateChart(view.t);
  document.getElementById('slider').value = view.t;
  var clock = document.getElementById('clock');
  clock.textContent = 't = ' + format(view.t) + ' ';
  html('span', '', clock, '/ ' + format(PAYLOAD.windowEnd));
}

function setPlaying(playing) {
  view.playing = playing;
  view.last = null;
  var button = document.getElementById('play');
  button.setAttribute('aria-label', playing ? 'Pause' : 'Play');
  button.innerHTML = playing
    ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="#FFFFFF" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1"></rect><rect x="14" y="5" width="4" height="14" rx="1"></rect></svg>'
    : '<svg width="16" height="16" viewBox="0 0 24 24" fill="#FFFFFF" aria-hidden="true"><path d="M7 5l12 7-12 7z"></path></svg>';
}

function tick(now) {
  if (view.playing) {
    if (view.last !== null) {
      view.t += ((now - view.last) / 1000) * rate();
      if (view.t > PAYLOAD.windowEnd) {
        view.t = 0;
      }
      render();
    }
    view.last = now;
  }
  requestAnimationFrame(tick);
}

function step(direction) {
  setPlaying(false);
  var k = upper(stepTimes, view.t);
  if (direction > 0) {
    view.t = k < stepTimes.length ? stepTimes[k] : PAYLOAD.windowEnd;
  } else {
    var j = k - 1;
    while (j >= 0 && stepTimes[j] >= view.t - 1e-9) {
      j--;
    }
    view.t = j >= 0 ? stepTimes[j] : 0;
  }
  render();
}

function collectStepTimes() {
  var seen = {};
  var keys = ['log', 'playback'];
  for (var k = 0; k < keys.length; k++) {
    var events = PAYLOAD[keys[k]].events;
    for (var i = 0; i < events.length; i++) {
      if (events[i][0] <= PAYLOAD.windowEnd && !seen[events[i][0]]) {
        seen[events[i][0]] = true;
        stepTimes.push(events[i][0]);
      }
    }
  }
  stepTimes.sort(function (a, b) { return a - b; });
}

function wireControls() {
  var slider = document.getElementById('slider');
  slider.max = PAYLOAD.windowEnd;
  slider.step = PAYLOAD.windowEnd / 2000;
  slider.addEventListener('input', function () {
    setPlaying(false);
    view.t = Number(slider.value);
    render();
  });
  document.getElementById('play').addEventListener('click', function () { setPlaying(!view.playing); });
  document.getElementById('restart').addEventListener('click', function () { view.t = 0; render(); });
  document.getElementById('back').addEventListener('click', function () { step(-1); });
  document.getElementById('forward').addEventListener('click', function () { step(1); });
  document.getElementById('labels').addEventListener('change', function (event) {
    view.labels = event.target.checked;
    render();
  });
  document.getElementById('handoffs').addEventListener('change', function (event) {
    view.handoffs = event.target.checked;
    render();
  });
  var holder = document.getElementById('speeds');
  var buttons = [];
  for (var s = 0; s < SPEEDS.length; s++) {
    var button = html('button', 'pill', holder, SPEEDS[s] + '×');
    button.setAttribute('aria-pressed', SPEEDS[s] === view.speed ? 'true' : 'false');
    button.dataset.speed = SPEEDS[s];
    button.addEventListener('click', function (event) {
      view.speed = Number(event.currentTarget.dataset.speed);
      for (var b = 0; b < buttons.length; b++) {
        buttons[b].setAttribute('aria-pressed', buttons[b] === event.currentTarget ? 'true' : 'false');
      }
      render();
    });
    buttons.push(button);
  }
}

function start() {
  lanes.log = drawLane('log', 'Event log', 'what happened');
  lanes.playback = drawLane('playback', 'Playback', 'replication ' + PAYLOAD.replication + ' · seed ' + PAYLOAD.seed);
  drawChart();
  collectStepTimes();
  wireControls();
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  view.t = still ? PAYLOAD.windowEnd / 2 : 0;
  setPlaying(!still);
  render();
  requestAnimationFrame(tick);
}

start();
</script>
</body>
</html>
"""


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(LOGO, width="stretch")
    st.caption(f"ergminer v{ergminer.__version__}")

    # Pipeline progress checklist (read-only checkboxes) in a collapsible box.
    steps = [("Log loaded", SS.log_df is not None), ("ERG mined", SS.erg is not None),
             ("Playback run", SS.trace is not None), ("Conformance", SS.conf is not None)]
    n_done = sum(d for _, d in steps)
    with st.expander(f"Progress ({n_done}/{len(steps)})", expanded=True):
        st.progress(n_done / len(steps))
        for i, (name, done) in enumerate(steps):
            # Unique key per state so the checkbox re-renders when status changes.
            st.checkbox(name, value=done, disabled=True, key=f"prog_{i}_{done}")

        # Short summary of the mined ERG.
        if SS.erg is not None:
            s = SS.erg.get_statistics()
            st.caption(f"**{SS.erg.name}** — {s['num_nodes']} nodes, {s['num_arcs']} arcs, "
                       f"{s['num_state_variables']} state vars")
            if SS.conf is not None:
                st.caption(f"Conformance score: **{SS.conf.overall_score:.3f}**")

    # Session controls.
    with st.expander("Session"):
        if st.button("Clear results (keep data)", width="stretch"):
            for k in ("miner", "erg", "sim_log", "trace", "pb_log", "conf", "replay"):
                SS[k] = None
            st.rerun()
        if st.button("Reset everything", type="primary", width="stretch"):
            for k in ("raw_df", "log_df", "cols", "miner", "erg", "sim_log",
                      "trace", "pb_log", "conf", "replay"):
                SS[k] = None
            st.rerun()

tab_load, tab_mine, tab_sv, tab_play, tab_replay = st.tabs(
    ["1. Load Data", "2. Mining", "3. State Variables", "4. Playback / Conformance",
     "5. Replay"])


# ── Tab 1: Load data ─────────────────────────────────────────────────────────
with tab_load:
    st.header("Load event log")
    src = st.radio("Source", ["Upload CSV", "Upload XES"],
                   horizontal=True)

    # Read the uploaded file into SS.raw_df.
    if src == "Upload CSV":
        up = st.file_uploader("CSV event log", type=["csv"])
        if up is not None:
            SS.raw_df = pd.read_csv(up)
    elif src == "Upload XES":
        up = st.file_uploader("XES event log", type=["xes"])
        if up is not None and st.button("Parse XES"):
            import pm4py
            # pm4py needs a file path, so write the upload to a temp file.
            with tempfile.NamedTemporaryFile(suffix=".xes", delete=False) as f:
                f.write(up.getvalue())
                path = f.name
            try:
                SS.raw_df = pm4py.convert_to_dataframe(pm4py.read_xes(path))
            finally:
                os.remove(path)

    raw = SS.raw_df
    if raw is not None:
        st.subheader("Raw data preview")
        st.dataframe(raw.head(200), width="stretch")

        cols = list(raw.columns)

        def pick(label, candidates, optional=False):
            """Column selectbox that preselects the first matching candidate."""
            opts = (["<none>"] if optional else []) + cols
            idx = next((opts.index(c) for c in candidates if c in opts), 0)
            return st.selectbox(label, opts, index=idx)

        st.subheader("Column mapping")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            case_col = pick("Case ID", ["case_id", "case:concept:name"])
        with c2:
            act_col = pick("Activity", ["activity_name", "activity", "concept:name"])
        with c3:
            ts_col = pick("Timestamp", ["timestamp", "time:timestamp"])
        with c4:
            res_col = pick("Resource", ["resource_id", "resource", "org:resource"],
                           optional=True)
        c1, c2 = st.columns(2)
        remove_inc = c1.checkbox("Remove incomplete / partial traces", True)
        min_ev = c2.number_input("Min events per trace", 1, 100, 2)

        # Preprocess the log with ergminer and reset downstream results.
        if st.button("Load log", type="primary"):
            try:
                res = None if res_col == "<none>" else res_col
                SS.log_df = ergminer.read_dataframe(
                    raw, case_col, act_col, ts_col, res,
                    remove_incomplete_traces=remove_inc,
                    min_events_per_trace=int(min_ev))
                SS.cols = dict(case=case_col, act=act_col, ts=ts_col, res=res,
                               remove_inc=remove_inc, min_ev=int(min_ev))
                SS.miner = SS.erg = SS.sim_log = SS.trace = SS.conf = SS.replay = None
                st.success("Log loaded.")
            except Exception as e:  # surface library errors in the UI
                st.error(f"Failed to load log: {e}")

    # Summary statistics of the loaded log.
    if SS.log_df is not None:
        df, c = SS.log_df, SS.cols
        st.subheader("Log statistics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Events", len(df))
        m2.metric("Cases", df[c["case"]].nunique())
        m3.metric("Activities", df[c["act"]].nunique())
        m4.metric("Resources", df[c["res"]].nunique() if c["res"] else "-")

        l, r = st.columns(2)
        with l:
            st.markdown("**Activity frequency**")
            st.bar_chart(df[c["act"]].value_counts())
        with r:
            st.markdown("**Trace length distribution**")
            st.bar_chart(df.groupby(c["case"]).size().value_counts().sort_index())

        variants = (df.sort_values(c["ts"]).groupby(c["case"])[c["act"]]
                    .agg(" → ".join).value_counts().rename("cases"))
        st.markdown("**Top variants**")
        st.dataframe(variants.head(20), width="stretch")


# ── Tab 2: Mining ────────────────────────────────────────────────────────────
with tab_mine:
    st.header("Mine Event Relationship Graph")
    if require(SS.log_df is not None, "Load an event log first."):
        # Delay-analysis tuning (defaults from DelayConfig).
        with st.expander("Delay configuration", expanded=False):
            d = DelayConfig()
            c1, c2, c3 = st.columns(3)
            imm_thr = c1.number_input("Immediate threshold (s)", 0.0, 1e6,
                                      d.immediate_threshold, format="%.4f")
            imm_frac = c2.number_input("Immediate fraction min", 0.0, 1.0,
                                       d.immediate_fraction_min)
            blk_frac = c3.number_input("Resource-blocked fraction min", 0.0, 1.0,
                                       d.resource_blocked_fraction_min)
            min_n = c1.number_input("Min sample size", 1, 10000, d.min_sample_size)
            min_p = c2.number_input("Min KS p-value", 0.0, 1.0, d.min_p_value)
            ks_tol = c3.number_input("KS stat tolerance", 0.0, 1.0, d.ks_stat_tolerance)

        # Extra columns can be used as case attributes for guard detection.
        c = SS.cols
        attr_opts = [x for x in SS.log_df.columns
                     if x not in (c["case"], c["act"], c["ts"], c["res"])]
        case_attrs = st.multiselect("Case attributes for guard detection", attr_opts)
        erg_name = st.text_input("ERG name", "Mined_ERG")

        # Run the full mining pipeline and show per-step timings.
        if st.button("Run mining", type="primary"):
            cfg = DelayConfig(imm_thr, imm_frac, blk_frac, int(min_n), min_p, ks_tol)
            miner = ERGMiner(verbose=False, delay_config=cfg)
            # ERGMiner needs a resource column; for a log without one, mine with
            # an all-empty column, as ergminer.discover_erg does.
            mine_df, mine_res = SS.log_df, c["res"]
            if mine_res is None:
                mine_df = SS.log_df.copy()
                mine_df["_no_resource"] = None
                mine_res = "_no_resource"
            with st.status("Mining ERG…", expanded=True) as status:
                try:
                    miner.mine(dataframe=mine_df, case_id_col=c["case"],
                               activity_col=c["act"], timestamp_col=c["ts"],
                               resource_col=mine_res,
                               case_attributes=case_attrs or None,
                               remove_incomplete_partial_traces=c["remove_inc"],
                               min_events_per_trace=c["min_ev"], erg_name=erg_name)
                    for _, row in miner.timing_df.iterrows():
                        st.write(f"✔ {row['step']}: {row['duration_seconds']:.3f}s")
                    SS.miner, SS.erg = miner, miner.erg
                    SS.sim_log = SS.trace = SS.conf = SS.replay = None
                    status.update(label="Mining complete", state="complete")
                except Exception as e:
                    status.update(label="Mining failed", state="error")
                    st.error(str(e))

    # Display the mined ERG.
    if SS.erg is not None:
        erg, miner = SS.erg, SS.miner
        stats = erg.get_statistics()
        cols = st.columns(len(stats))
        for col, (k, v) in zip(cols, stats.items()):
            col.metric(k.replace("_", " "), v)

        st.subheader("ERG graph")
        st.graphviz_chart(erg_dot(erg), width="stretch")

        l, r = st.columns(2)
        with l:
            st.markdown("**Activity → queueing type mapping**")
            st.dataframe(pd.Series(miner.activity_mapping, name="type"),
                         width="stretch")
        with r:
            st.markdown("**Pipeline step timing**")
            st.bar_chart(miner.timing_df[miner.timing_df.step != "total"]
                         .set_index("step"))

        st.markdown("**Nodes**")
        st.dataframe(pd.DataFrame([n.to_dict() for n in erg.nodes.values()]),
                     width="stretch")
        st.markdown("**Arcs**")
        arcs = pd.DataFrame([a.to_dict() for a in erg.arcs])
        # Stringify nested columns so Arrow can display them.
        arcs["distribution_params"] = arcs["distribution_params"].astype(str)
        arcs["state_updates"] = arcs["state_updates"].astype(str)
        st.dataframe(arcs, width="stretch")

        # Download the ERG in various formats.
        st.subheader("Export")
        c1, c2, c3 = st.columns(3)
        c1.download_button("ERG JSON", erg.to_json(), f"{erg.name}.json")
        c2.download_button("ERGML", erg_to_ergml(erg), f"{erg.name}.ergml")
        c3.download_button("DOT", erg.generate_graphviz_dot(), f"{erg.name}.dot")


# ── Tab 3: State variables ───────────────────────────────────────────────────
with tab_sv:
    st.header("State variables")
    if require(SS.erg is not None, "Mine an ERG first."):
        erg = SS.erg
        sv = pd.DataFrame([v.to_dict() for v in erg.state_variables.values()])
        if sv.empty:
            st.warning("No state variables were identified.")
        else:
            l, r = st.columns([2, 1])
            l.dataframe(sv, width="stretch")
            r.bar_chart(sv["variable_type"].value_counts())

        st.subheader("State-update equations per node")
        eq_rows = [{"node": n.name, "event_type": n.event_type,
                    "resource": n.resource, "equation": eq}
                   for n in erg.nodes.values() for eq in n.state_update_equations]
        st.dataframe(pd.DataFrame(eq_rows), width="stretch")

        # Arcs with real guards (ignore plain "p=..." probability labels).
        st.subheader("State-conditioned (guarded) arcs")
        g = [{"source": a.source, "target": a.target, "guard": a.guard_condition,
              "probability": a.probability, "type": a.arc_type}
             for a in erg.arcs
             if a.guard_condition and not str(a.guard_condition).startswith("p=")]
        if g:
            st.dataframe(pd.DataFrame(g), width="stretch")
        else:
            st.caption("No state-conditioned arcs.")

        # Show which nodes update a chosen variable.
        if not sv.empty:
            st.subheader("Inspect a variable")
            var = st.selectbox("Variable", sv["name"])
            touching = [n.name for n in erg.nodes.values()
                        if any(var in eq for eq in n.state_update_equations)]
            st.write("Updated at nodes:", ", ".join(touching) or "-")
            hl = st.selectbox("Highlight node in graph", ["<none>"] + touching)
            st.graphviz_chart(erg_dot(erg, None if hl == "<none>" else hl),
                              width="stretch")


# ── Tab 4: Playback / Conformance ────────────────────────────────────────────
with tab_play:
    st.header("Playback & conformance")
    if require(SS.erg is not None, "Mine an ERG first."):
        erg = SS.erg
        sub_pb, sub_conf = st.tabs(["Playback", "Conformance"])

        # Playback: single recorded simulation run.
        with sub_pb:
            c1, c2 = st.columns(2)
            sim_time = c1.number_input("Simulation horizon", 1.0, 1e9, 5000.0)
            seed = c2.number_input("Seed", 0, 10**6, 42)
            if st.button("Run playback", type="primary"):
                with st.spinner("Simulating…"):
                    try:
                        SS.trace, pb_log = run_recorded_playback(erg, sim_time, int(seed))
                        SS.pb_log = pb_log
                    except Exception as e:
                        st.error(f"Playback failed: {e}")

            tr = SS.trace
            if tr is not None and not tr.empty:
                state_cols = [x for x in tr.columns
                              if x not in ("time", "case_id", "node")]
                m1, m2, m3 = st.columns(3)
                m1.metric("Processed events", len(tr))
                m2.metric("Cases started", tr["case_id"].nunique())
                m3.metric("Completed-case log rows", len(SS.pb_log))

                # State variables over simulated time.
                st.subheader("State trajectories")
                shown = st.multiselect("Variables", state_cols, state_cols)
                if shown:
                    st.line_chart(tr.set_index("time")[shown])

                # Step through events; current node highlighted in the graph.
                st.subheader("Step-through")
                step = st.slider("Event #", 0, len(tr) - 1, 0)
                row = tr.iloc[step]
                l, r = st.columns([1, 2])
                with l:
                    st.write(f"**t = {row['time']:.3f}**  case **{row['case_id']}** "
                             f"at **{row['node']}**")
                    st.dataframe(row[state_cols].rename("value"),
                                 width="stretch")
                with r:
                    st.graphviz_chart(erg_dot(erg, row["node"]),
                                      width="stretch")

                st.subheader("Simulated event log")
                st.dataframe(SS.pb_log.head(500), width="stretch")
                st.download_button("Download simulated log",
                                   SS.pb_log.to_csv(index=False), "sim_log.csv")
            elif tr is not None:
                st.warning("Playback produced no events.")

        # Conformance: multiple simulation runs compared against the log.
        with sub_conf:
            c1, c2, c3 = st.columns(3)
            n_sims = c1.number_input("Replications", 1, 200, 10)
            c_time = c2.number_input("Sim horizon", 1.0, 1e9, 5000.0, key="c_time")
            c_seed = c3.number_input("Base seed", 0, 10**6, 42, key="c_seed")
            if st.button("Run conformance", type="primary"):
                c = SS.cols
                # Pass the log as loaded, with plain activity names: the checker
                # expands them to node names ('START_SERVICE (System1_M1)') from
                # the resource column itself.  The miner's event_log_df is already
                # expanded, so names were expanded twice, matched no node, and
                # variant coverage, node visit and arc firing checks scored ~0.
                log = SS.log_df
                with st.spinner("Simulating & checking…"):
                    try:
                        SS.sim_log = play_out(erg, n=int(n_sims), sim_time=c_time,
                                              seed=int(c_seed))
                        SS.conf = conformance_erg(
                            log, erg, sim_log=SS.sim_log, sim_time=c_time,
                            case_id_col=c["case"], activity_col=c["act"],
                            timestamp_col=c["ts"],
                            resource_col=c["res"] or "resource_id")
                    except Exception as e:
                        st.error(f"Conformance failed: {e}")

            res = SS.conf
            if res is not None:
                st.metric("Overall score", f"{res.overall_score:.3f}")
                gcols = st.columns(max(len(res.group_scores), 1))
                for col, (g, v) in zip(gcols, res.group_scores.items()):
                    col.metric(g, f"{v['score']:.3f}",
                               "pass" if v["pass"] else "fail",
                               delta_color="normal" if v["pass"] else "inverse")
                st.dataframe(res.summary_df, width="stretch")

                score_col = next((x for x in res.summary_df.columns
                                  if x.lower() == "score"), None)
                check_col = next((x for x in res.summary_df.columns
                                  if x.lower() == "check"), None)
                if score_col and check_col:
                    st.bar_chart(res.summary_df.set_index(check_col)[score_col])

                with st.expander("Raw check details"):
                    for k, v in res.checker_results.items():
                        st.markdown(f"**{k}** — score: `{v.get('score')}`")
                        st.json({kk: (vv if isinstance(vv, (int, float, str, bool))
                                      else str(vv)[:2000])
                                 for kk, vv in v.items()}, expanded=False)

                sl = SS.sim_log
                if sl is not None and not sl.empty:
                    st.subheader("Activity frequency: observed vs simulated")
                    obs = SS.miner.event_log_df[SS.cols["act"]].value_counts(normalize=True)
                    sim = sl["activity_name"].value_counts(normalize=True)
                    st.bar_chart(pd.DataFrame({"observed": obs, "simulated": sim}).fillna(0))


# ── Tab 5: Replay ────────────────────────────────────────────────────────────
# The log and one playback run, animated on the ERG on one clock.
with tab_replay:
    st.header("Animated replay")
    if require(SS.erg is not None, "Mine an ERG first."):
        erg = SS.erg
        st.caption("The event log and one playback replication, animated on the mined "
                   "ERG on one clock. Each dot is a case. A node turns gold when it fires "
                   "and counts its firings; dots waiting on an arc are a queue. "
                   "Replication k uses seed + k − 1, the same as run k of the "
                   "Conformance check in tab 4.")
        c = SS.cols
        log_end = float(rp_times(SS.log_df[c["ts"]]).max())
        with st.form("replay_form"):
            c1, c2, c3, c4 = st.columns([1, 1, 2, 1], vertical_alignment="bottom")
            rp_rep = c1.number_input("Replication", 1, 200, 1)
            rp_seed = c2.number_input("Base seed", 0, 10**6, 42)
            rp_until = c3.number_input("Replay until (time units)", 0.01, 1e12,
                                       max(rp_round(REPLAY_SHARE * log_end), 0.01))
            build = c4.form_submit_button("Build replay", type="primary", width="stretch")
        if build:
            with st.spinner(f"Playing replication {int(rp_rep)} and building the replay…"):
                try:
                    payload = replay_payload(SS.log_df, c, erg, int(rp_rep), int(rp_seed),
                                             float(rp_until))
                    SS.replay = {"page": replay_page(payload),
                                 "height": replay_height(payload), "notes": payload["notes"]}
                except Exception as e:
                    st.error(f"Replay failed: {e}")
        if SS.replay is None:
            st.info("Choose a replication and press **Build replay**.")
        else:
            for note in SS.replay["notes"]:
                st.caption(f":orange[{note}]")
            embed_page(SS.replay["page"], SS.replay["height"])
