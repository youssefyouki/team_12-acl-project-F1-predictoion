"""app.py - Streamlit UI: chat view + prediction view.   Run: streamlit run app.py"""
import datetime

import pandas as pd
import streamlit as st

from pipeline import Session, handle_turn
from llm.client import ask, MODELS
from prediction import PodiumPredictor, ValidationError, FEATURE_RANGES, FEATURE_HELP
from build_case_features import build_feature_table, row_to_record

st.set_page_config(page_title="F1 Graph-RAG Assistant", layout="wide")
ss = st.session_state

# ---------------------------------------------------------------- cached resources
@st.cache_resource
def get_predictor():
    return PodiumPredictor()


@st.cache_resource
def get_table():
    return build_feature_table("data")


# ---------------------------------------------------------------- feature definitions
INT_F = ["grid_filled", "quali_pos", "drv_standing_prev", "con_standing_prev"]
BIN_F = ["grid_is_zero", "is_first_race_driver", "is_first_race_constructor"]
STEP = {"driver_podium_rate_5_filled": 0.05, "constructor_podium_rate_5_filled": 0.05,
        "driver_points_avg_5_filled": 0.5, "constructor_points_avg_5_filled": 0.5,
        "drv_pts_prev": 1.0, "con_pts_prev": 1.0}
FEATS = ["grid_filled", "quali_pos", "grid_is_zero", "driver_podium_rate_5_filled",
         "driver_points_avg_5_filled", "is_first_race_driver",
         "constructor_podium_rate_5_filled", "constructor_points_avg_5_filled",
         "is_first_race_constructor", "drv_pts_prev", "drv_standing_prev",
         "con_pts_prev", "con_standing_prev"]
DEFAULTS = {"grid_filled": 10, "quali_pos": 10, "grid_is_zero": False,
            "driver_podium_rate_5_filled": 0.0, "driver_points_avg_5_filled": 2.0,
            "is_first_race_driver": False, "constructor_podium_rate_5_filled": 0.1,
            "constructor_points_avg_5_filled": 6.0, "is_first_race_constructor": False,
            "drv_pts_prev": 0.0, "drv_standing_prev": 10, "con_pts_prev": 0.0,
            "con_standing_prev": 5}


def fkey(f):
    return "f_" + f


def f_range(f):
    v = FEATURE_RANGES.get(f)
    if isinstance(v, dict):
        return v.get("min"), v.get("max")
    return (v[0], v[1]) if v else (None, None)


def cast(f, v):
    if f in BIN_F:
        return bool(v)
    return int(v) if f in INT_F else float(v)


# ---------------------------------------------------------------- chat helpers
EDGES = [("result_id", "Result", "BY_DRIVER", "driver_id", "Driver"),
         ("result_id", "Result", "FOR_CONSTRUCTOR", "constructor_id", "Constructor"),
         ("result_id", "Result", "FOR_RACE", "race_id", "Race"),
         ("race_id", "Race", "AT_CIRCUIT", "circuit_id", "Circuit")]


def show_subgraph(rows):
    nodes, edges = set(), set()
    for r in rows[:15]:
        for a, al, rel, b, bl in EDGES:
            if r.get(a) is not None and r.get(b) is not None:
                na, nb = (al, r[a]), (bl, r[b])
                nodes |= {na, nb}
                edges.add((na, rel, nb))
    if not edges:
        return
    dot = "digraph{rankdir=LR;node[shape=box,fontsize=10];edge[fontsize=9];"
    dot += "".join(f'"{l}{i}"[label="{l}\\n{i}"];' for l, i in nodes)
    dot += "".join(f'"{a[0]}{a[1]}"->"{b[0]}{b[1]}"[label="{rel}"];' for a, rel, b in edges) + "}"
    st.graphviz_chart(dot)
    c1, c2 = st.columns(2)
    c1.caption("Nodes")
    c1.dataframe(pd.DataFrame(sorted(nodes), columns=["label", "id"]), hide_index=True)
    c2.caption("Edges")
    c2.dataframe(pd.DataFrame([(f"{a[0]} {a[1]}", rel, f"{b[0]} {b[1]}") for a, rel, b in sorted(edges)],
                              columns=["from", "relationship", "to"]), hide_index=True)
    st.caption("Relationship statements: " + ", ".join(
        sorted({f"({a[0]})-[:{rel}]->({b[0]})" for a, rel, b in edges})))


def show_trace(m):
    res = m["result"]
    with st.expander("Retrieval trace"):
        st.markdown(f"**Intent:** `{m['intent']}`")
        st.markdown(f"**Entities:** {m['labels']}")
        if res.get("is_graphical"):
            show_subgraph(res["rows"])
        else:
            st.dataframe(pd.DataFrame(res["rows"]), hide_index=True)
        st.markdown("**Cypher**")
        st.code(res["cypher"], language="cypher")
        st.markdown("**Parameters**")
        st.json(res["params"])
        st.markdown("**Raw results**")
        st.json(res["rows"])


def render(m):
    if m["role"] == "user":
        st.write(m["text"])
    elif m["kind"] != "answer":
        st.write(m["text"])                 # clarification / refusal / no data: no trace
    else:
        cols = st.columns(len(m["answers"]))
        for c, a in zip(cols, m["answers"]):
            with c:
                st.markdown(f"**{a['model']}**")
                if a["error"]:
                    st.error(a["error"])
                st.write(a["answer"])
                st.caption(f"{a['latency']} s | {a['input_tokens']} in / {a['output_tokens']} out")
        if m["result"].get("note"):
            st.caption(m["result"]["note"])
        show_trace(m)


def chat_view(sess):
    st.title("F1 assistant")
    for m in ss.msgs:
        with st.chat_message(m["role"]):
            render(m)
    q = st.chat_input("Ask a Formula 1 question...")
    if not q:
        return
    ss.msgs.append({"role": "user", "text": q})
    with st.spinner("Thinking..."):
        out = handle_turn(sess, q, [ss.m1, ss.m2])
    out["role"] = "assistant"
    ss.msgs.append(out)
    if out["kind"] == "prediction":
        ss.prefill, ss.prefill_new, ss.goto = out["entities"], True, "Prediction"
    st.rerun()


# ---------------------------------------------------------------- prediction helpers
def find_row(table, ent):
    have_race = ent.get("race") is not None or ent.get("year") is not None or ent.get("gp_name")
    if ent.get("driver") is None or not have_race:
        return None
    t = table[table.driverId == int(ent["driver"])]
    if ent.get("race") is not None:
        t = t[t.raceId == int(ent["race"])]
    else:
        if ent.get("year") is not None:
            t = t[t.year == int(ent["year"])]
        gp = str(ent.get("gp_name") or "").lower().replace("grand prix", "").strip()
        if gp:
            t = t[t.race_name.str.lower().str.contains(gp, regex=False)]
    return t.iloc[0] if len(t) == 1 else None


def apply_prefill(ent, table):
    ss.pf_default, ss.pf_loaded = set(FEATS), False
    row = find_row(table, ent)
    ss.pf_row = row
    src = row if row is not None else {}
    for key, ek, col in [("pf_driver", "driver", "driverId"), ("pf_constructor", "constructor", "constructorId"),
                         ("pf_circuit", "circuit", "circuitId")]:
        v = src[col] if col in src else ent.get(ek)
        if v is not None:
            ss[key] = int(v)
    if row is not None:
        ss.pf_year, ss.pf_race = int(row["year"]), f"{int(row['year'])} {row['race_name']}"
        ss.pf_date = datetime.date.fromisoformat(str(row["date"])[:10])
    elif ent.get("year") is not None:
        ss.pf_year = int(ent["year"])
    for f in FEATS:
        ss[fkey(f)] = DEFAULTS[f]
    ss[fkey("has_quali")] = True


def load_real_values():
    rec = row_to_record(ss.pf_row)
    for f in FEATS:
        ss[fkey(f)] = cast(f, rec[f])
    ss[fkey("has_quali")] = bool(rec.get("has_quali", 1))
    ss.pf_default, ss.pf_loaded = set(), True


def lines(errs):
    if isinstance(errs, dict):
        return [f"{k}: {v}" for k, v in errs.items()]
    return [str(e) for e in errs]


def feature_input(f, col):
    ss.setdefault(fkey(f), DEFAULTS[f])
    lo, hi = f_range(f)
    help_txt = (FEATURE_HELP.get(f, "") + (f" Allowed range: {lo} to {hi}." if lo is not None else "")).strip()
    label = f.replace("_", " ") + (" :gray[(default)]" if f in ss.pf_default else "")
    cb = lambda f=f: ss.pf_default.discard(f)
    with col:
        if f in BIN_F:
            st.checkbox(label, key=fkey(f), help=help_txt, on_change=cb)
        else:
            st.number_input(label, key=fkey(f), step=1 if f in INT_F else STEP.get(f, 0.5),
                            help=help_txt, on_change=cb)


def prediction_view(sess):
    st.title("Podium prediction")
    pred, table = get_predictor(), get_table()
    if not pred.ready:
        st.error(f"Model not loaded: {pred.error}")
        return
    if ss.pop("prefill_new", False):
        apply_prefill(ss.get("prefill", {}), table)
    ss.setdefault("pf_default", set(FEATS))
    ss.setdefault("pf_row", None)
    ss.setdefault(fkey("has_quali"), True)

    names = {k: dict(table.drop_duplicates(i)[[i, n]].values) for k, i, n in
             [("d", "driverId", "driver_name"), ("c", "constructorId", "constructor_name"),
              ("t", "circuitId", "circuit_name")]}
    def opts(k):
        return sorted(names[k], key=lambda i: str(names[k][i]))

    st.subheader("Race")
    c1, c2, c3 = st.columns(3)
    drv = c1.selectbox("Driver", opts("d"), format_func=names["d"].get, key="pf_driver")
    con = c2.selectbox("Constructor", opts("c"), format_func=names["c"].get, key="pf_constructor")
    cir = c3.selectbox("Circuit", opts("t"), format_func=names["t"].get, key="pf_circuit")
    ss.setdefault("pf_year", 2024)
    ss.setdefault("pf_date", datetime.date(2024, 7, 7))
    ss.setdefault("pf_race", "")
    year = c1.number_input("Season", 1950, 2030, key="pf_year")
    date = c2.date_input("Race date (graph facts use only earlier races)", key="pf_date")
    race_name = c3.text_input("Race name (optional)", key="pf_race")

    st.subheader("Pre-race features")
    if ss.pf_row is not None:
        st.button("Load the real pre-race values for this race", on_click=load_real_values)
    st.caption("Values marked (default) were not supplied; edit any of them.")
    cols = st.columns(3)
    for i, f in enumerate(FEATS):
        feature_input(f, cols[i % 3])
    has_q = cols[0].checkbox("Qualifying result available", key=fkey("has_quali"))

    if not st.button("Predict", type="primary"):
        show_prediction_result()
        return
    rec = {f: cast(f, ss[fkey(f)]) for f in FEATS}
    rec = {k: (int(v) if isinstance(v, bool) else v) for k, v in rec.items()}
    rec["has_quali"] = int(has_q)
    if not has_q:
        rec["quali_pos"] = rec["grid_filled"]
    rec["quali_grid_gap"] = rec["grid_filled"] - rec["quali_pos"]
    row = ss.pf_row
    actual = int(row["positionOrder"]) if (ss.get("pf_loaded") and row is not None
                                           and int(row["driverId"]) == drv) else None
    try:
        exp = pred.explain(rec, driver_id=int(drv), constructor_id=int(con), circuit_id=int(cir),
                           race_date=str(date), race_year=int(year), driver_name=names["d"][drv],
                           constructor_name=names["c"][con], circuit_name=names["t"][cir],
                           race_name=race_name or str(year), actual_finish=actual,
                           runner=sess.runner, strict=True)
    except ValidationError as e:
        ss.pop("pred_out", None)
        st.error("Prediction refused. Fix these fields:\n\n" + "\n".join("- " + l for l in lines(e.errors)))
        return
    with st.spinner("Writing the explanation..."):
        llm = ask(ss.m1, exp["prompt"])
    ss.pred_out = {"exp": exp, "llm": llm, "actual": actual, "defaults": sorted(ss.pf_default)}
    show_prediction_result()


def show_prediction_result():
    out = ss.get("pred_out")
    if not out:
        return
    exp, llm, actual = out["exp"], out["llm"], out["actual"]
    if out.get("defaults"):
        st.warning("These features were still default values, not real race data: "
                   + ", ".join(out["defaults"])
                   + ". This result is not about the real race. Load the real values "
                     "or edit them, then predict again.")
    p, sh = exp["prediction"], exp["shap"]
    st.subheader("Result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model score", f"{p['podium_score']:.3f}")
    m2.metric("Predicted class", "Podium" if p["predicted_podium"] else "Not podium")
    m3.metric("Threshold", f"{p['threshold']:.3f}")
    m4.metric("Actual finish", f"P{actual}" if actual else "not known")
    st.caption("The score is an uncalibrated model output, not a true probability.")
    left, right = st.columns(2)
    with left:
        st.image(exp["waterfall_fig"], caption="Local SHAP explanation")
    with right:
        st.markdown(f"**Explanation ({llm['model']})**")
        if llm["error"]:
            st.error(llm["error"])           # no rows to fall back on
        else:
            st.write(llm["answer"])
        st.caption("Pushed the score up: " + ", ".join(x["label"] for x in sh["top_positive"]))
        st.caption("Pushed the score down: " + ", ".join(x["label"] for x in sh["top_negative"]))


# ---------------------------------------------------------------- main
ss.setdefault("msgs", [])
if "sess" not in ss:
    with st.spinner("Loading models..."):
        ss.sess = Session("data")
sess = ss.sess
if "goto" in ss:
    ss.view = ss.pop("goto")

with st.sidebar:
    st.radio("View", ["Chat", "Prediction"], key="view")
    st.selectbox("Model A", MODELS, index=0, key="m1")
    st.selectbox("Model B", MODELS, index=min(1, len(MODELS) - 1), key="m2")
    st.subheader("Entity cache")
    st.json(sess.last_labels or {})
    with st.expander("Raw cache"):
        st.json(sess.cache or {})
    if sess.runner is None:
        st.warning(f"Neo4j unavailable: {sess.runner_error}")

(chat_view if ss.view == "Chat" else prediction_view)(sess)