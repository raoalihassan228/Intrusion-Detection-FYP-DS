import pandas as pd, streamlit as st

st.set_page_config(page_title="Network intrusion detection", layout="wide")
st.title("Multi-view network intrusion detection")
try:
    res, per, s, shap = (pd.read_csv(f"artifacts/{n}.csv") for n in ["metrics","per_attack","sample","shap"])
except FileNotFoundError:
    st.error("Results not found. Run train.py first, from this folder."); st.stop()

a, b, c, d = st.tabs(["Compare models", "Attack types", "Check a flow", "Network graph"])
with a:
    st.dataframe(res.round(4), hide_index=True, width="stretch")
    st.bar_chart(res.set_index("Model")[["F1","PR_AUC"]], stack=False)
with b:
    st.caption("Share of each attack's test flows that each model caught.")
    st.dataframe(per.pivot(index="Attack", columns="Model", values="Detected").round(3), width="stretch")
with c:
    only = st.checkbox("Show attacks only", True)
    pool = s[s.Label != "BENIGN"] if only and (s.Label != "BENIGN").any() else s
    i = st.selectbox("Flow", pool.index, format_func=lambda k: f"{k}: {s['Source IP'][k]} to {s['Destination IP'][k]}")
    score = s["p_Fusion"][i]
    st.metric("Fusion attack probability", f"{score:.1%}")
    st.write("Fusion says:", "**attack**" if score > .5 else "**normal**", "| True label:", s.Label[i])
    st.bar_chart(s.loc[i, [x for x in s if x.startswith("p_")]].astype(float).rename(lambda x: x[2:]), horizontal=True)
    st.caption("Anomaly models show a percentile among normal traffic, not a probability.")
    st.subheader("Why LightGBM scored it this way (SHAP)")
    top = shap.loc[i].abs().nlargest(10).index
    st.bar_chart(shap.loc[i, top], horizontal=True)
with d:
    block = st.selectbox("2-minute window", sorted(s.block.unique()))
    g = s[s.block == block].assign(bad=lambda x: x.p_Fusion > .5)
    e = g.groupby(["Source IP","Destination IP"]).bad.agg(["size","sum"]).sort_values(["sum","size"], ascending=False).head(30)
    dot = "".join(f'"{u}" -> "{v}" [color={"red" if r["sum"] else "gray"}, label="{int(r["size"])}"];' for (u,v), r in e.iterrows())
    st.graphviz_chart("digraph{rankdir=LR;" + dot + "}")
    st.caption("Red links contain flows flagged as attacks. Counts come from the demo sample.")
