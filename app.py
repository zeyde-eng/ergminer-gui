"""Streamlit GUI for visualising the ERGminer mining process.

Tabs:
    1. Load Data          - upload a CSV/XES event log and map its columns.
    2. Mining             - mine an Event Relationship Graph (ERG) and inspect it.
    3. State Variables    - view state variables, update equations and guards.
    4. Playback/Conformance - simulate the ERG and compare it with the log.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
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
for key in ("raw_df", "log_df", "cols", "miner", "erg", "sim_log", "trace", "pb_log", "conf"):
    SS.setdefault(key, None)


# ── ergminer 0.2.4 workarounds ───────────────────────────────────────────────
def _patched_get_event_log(self):
    """Workaround for ergminer 0.2.2–0.2.4: when the only end event is the silent
    synthetic 'End' node it is never logged, so the upstream filter drops
    every case. Track completion via processed end nodes instead."""
    cols = ['case_id', 'timestamp', 'activity_name', 'resource_id']
    if not self._log:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(self._log)
    done = getattr(self, "_completed_cases", None)
    if done is not None:
        df = df[df['case_id'].isin(done)]
    return df.sort_values(['timestamp', 'case_id'], kind='stable').reset_index(drop=True)


_orig_process = ERGPlayback._process


def _patched_process(self, time, case_id, node_id):
    """Record cases that reach an end node, then run the original handler."""
    if node_id in self.end_events:
        if not hasattr(self, "_completed_cases"):
            self._completed_cases = set()
        self._completed_cases.add(case_id)
    _orig_process(self, time, case_id, node_id)


ERGPlayback._process = _patched_process
ERGPlayback.get_event_log = _patched_get_event_log

# Same issue in conformance_erg: it filters the observed log to cases that
# contain an end-event activity, which never matches the synthetic 'End' node.
import ergminer.conformance as _conf_mod
from ergminer.erg_playback import parse_ergml as _parse_ergml


def _parse_ergml_real_ends(path):
    """parse_ergml() variant that drops silent synthetic end nodes."""
    name, nodes, arcs_from, starts, ends, caps, t = _parse_ergml(path)
    ends = [e for e in ends
            if e in nodes and nodes[e].event_type not in ERGPlayback._SILENT_TYPES]
    return name, nodes, arcs_from, starts, ends, caps, t


_conf_mod.parse_ergml = _parse_ergml_real_ends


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
            for k in ("miner", "erg", "sim_log", "trace", "pb_log", "conf"):
                SS[k] = None
            st.rerun()
        if st.button("Reset everything", type="primary", width="stretch"):
            for k in ("raw_df", "log_df", "cols", "miner", "erg", "sim_log",
                      "trace", "pb_log", "conf"):
                SS[k] = None
            st.rerun()

tab_load, tab_mine, tab_sv, tab_play = st.tabs(
    ["1. Load Data", "2. Mining", "3. State Variables", "4. Playback / Conformance"])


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
                SS.miner = SS.erg = SS.sim_log = SS.trace = SS.conf = None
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
                    SS.sim_log = SS.trace = SS.conf = None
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
