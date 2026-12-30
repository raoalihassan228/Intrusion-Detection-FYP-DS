"""Multi-view intrusion detection on CIC-IDS2017 (GeneratedLabelledFlows)."""
import argparse, glob, os, joblib, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--max-rows", type=int, default=600000)
p.add_argument("--epochs", type=int, default=5); args = p.parse_args()
rng = np.random.default_rng(42); torch.manual_seed(42)
DEV = "cuda" if torch.cuda.is_available() else "cpu"; W = 10
os.makedirs("artifacts", exist_ok=True)

# ---------- load ----------
files = glob.glob(os.path.join(args.data, "**", "*.csv"), recursive=True)
assert files, "No CSV files found"
frames = []
for f in files:
    d = pd.read_csv(f, encoding="latin1", low_memory=False)
    d.columns = d.columns.str.strip()
    frames.append(d.dropna(subset=["Label"]))
df = pd.concat(frames, ignore_index=True); del frames
t = pd.to_datetime(df["Timestamp"], dayfirst=True, format="mixed")
t = t + pd.to_timedelta(np.where(t.dt.hour < 8, 12, 0), unit="h")  # file uses 12-hour clock
df["Timestamp"] = t
df["block"] = t.dt.floor("10min")
# sample whole time blocks, so sequences and graphs stay intact
if len(df) > args.max_rows:
    sizes = df.groupby("block").size().sample(frac=1, random_state=42)
    df = df[df.block.isin(sizes[sizes.cumsum() <= args.max_rows].index)]
drop = ["Flow ID","Source IP","Source Port","Destination IP","Destination Port","Timestamp","Label","block","Fwd Header Length.1"]
feats = [c for c in df.columns if c not in drop]
df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf], np.nan)
df = df.dropna(subset=feats).drop_duplicates().sort_values("Timestamp").reset_index(drop=True)
y = (df["Label"].str.strip() != "BENIGN").astype(int).values

# ---------- split by time block (60/20/20) ----------
blocks = rng.permutation(df.block.unique()); n = len(blocks)
tr = df.block.isin(blocks[:int(.6*n)]).values
va = df.block.isin(blocks[int(.6*n):int(.8*n)]).values
te = ~(tr | va)
for name, m in [("train",tr),("val",va),("test",te)]:
    assert len(np.unique(y[m])) == 2, f"{name} has one class; increase --max-rows"
    print(name, m.sum(), "attack share", round(y[m].mean(),3))
scaler = StandardScaler().fit(df.loc[tr, feats])
X = np.clip(scaler.transform(df[feats]), -10, 10).astype("float32")
Xt = torch.tensor(X)
val_p, test_p = {}, {}
def keep(name, pv, pt): val_p[name], test_p[name] = pv, pt; print("done:", name)

# ---------- view 1: flow features ----------
rf_idx = rng.permutation(np.where(tr)[0])[:300000]
ml = {"Logistic Regression": LogisticRegression(max_iter=300, class_weight="balanced"),
      "Random Forest": RandomForestClassifier(100, max_depth=20, n_jobs=-1, class_weight="balanced"),
      "XGBoost": XGBClassifier(n_estimators=200, max_depth=8, tree_method="hist"),
      "LightGBM": LGBMClassifier(n_estimators=200, class_weight="balanced", verbose=-1)}
for name, m in ml.items():
    idx = rf_idx if name == "Random Forest" else np.where(tr)[0]
    m.fit(X[idx], y[idx])
    keep(name, m.predict_proba(X[va])[:,1], m.predict_proba(X[te])[:,1])
joblib.dump(ml["LightGBM"], "artifacts/lgbm.joblib")

# ---------- view 2: sequence of last W flows from the same source ----------
seq = np.zeros((len(df), W), dtype=np.int64)
for ids in df.groupby(["block","Source IP"]).indices.values():
    ids = np.sort(ids)
    pos = np.arange(len(ids))[:,None] - np.arange(W-1,-1,-1)
    seq[ids] = ids[np.clip(pos, 0, None)]
seq = torch.tensor(seq); F = len(feats)
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(F,128), nn.ReLU(), nn.Dropout(.2), nn.Linear(128,64), nn.ReLU(), nn.Linear(64,1))
    def forward(s, x): return s.n(x[:,-1]).squeeze(1)
class CNN(nn.Module):
    def __init__(s): super().__init__(); s.c = nn.Conv1d(F,64,3,padding=1); s.o = nn.Linear(64,1)
    def forward(s, x): return s.o(torch.relu(s.c(x.transpose(1,2))).amax(2)).squeeze(1)
class LSTM(nn.Module):
    def __init__(s): super().__init__(); s.r = nn.LSTM(F,64,batch_first=True); s.o = nn.Linear(64,1)
    def forward(s, x): return s.o(s.r(x)[0][:,-1]).squeeze(1)
class Transformer(nn.Module):
    def __init__(s):
        super().__init__(); s.i = nn.Linear(F,64); s.pos = nn.Parameter(torch.zeros(W,64))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,batch_first=True),2); s.o = nn.Linear(64,1)
    def forward(s, x): return s.o(s.e(s.i(x)+s.pos)[:,-1]).squeeze(1)
pos_w = torch.tensor(float((y[tr]==0).sum()/y[tr].sum()), device=DEV)
lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
def predict(net, m):
    net.eval(); ids = torch.tensor(np.where(m)[0])
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(Xt[seq[b]].to(DEV))).cpu().numpy() for b in ids.split(4096)])
for name, cls in [("MLP",MLP),("1D-CNN",CNN),("LSTM",LSTM),("Transformer",Transformer)]:
    net = cls().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3); ids = torch.tensor(np.where(tr)[0])
    for _ in range(args.epochs):
        net.train()
        for b in ids[torch.randperm(len(ids))].split(512):
            opt.zero_grad(); lossf(net(Xt[seq[b]].to(DEV)), torch.tensor(y[b.numpy()], dtype=torch.float32, device=DEV)).backward(); opt.step()
    keep(name, predict(net,va), predict(net,te))

# ---------- view 3: graph (IPs = nodes, flows = edges), GraphSAGE style ----------
graphs = []
for ids in df.groupby("block").indices.values():
    ips, inv = np.unique(np.r_[df["Source IP"].values[ids], df["Destination IP"].values[ids]].astype(str), return_inverse=True)
    s, d = torch.tensor(inv[:len(ids)]), torch.tensor(inv[len(ids):])
    graphs.append((torch.tensor(ids), s, d, len(ips)))
def mean_to_nodes(v, idx, n):
    out = torch.zeros(n, v.shape[1], device=v.device).index_add_(0, idx, v)
    return out / torch.bincount(idx, minlength=n).clamp(min=1)[:,None]
class GNN(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Linear(F,64); s.b = nn.Linear(128,64); s.o = nn.Sequential(nn.Linear(128+F,64), nn.ReLU(), nn.Linear(64,1))
    def forward(s, x, a, c, n):
        both = torch.cat([a,c]); h = torch.relu(s.a(mean_to_nodes(torch.cat([x,x]), both, n)))
        h = torch.relu(s.b(torch.cat([h, mean_to_nodes(h[torch.cat([c,a])], both, n)],1)))
        return s.o(torch.cat([h[a],h[c],x],1)).squeeze(1)
gnn = GNN().to(DEV); opt = torch.optim.Adam(gnn.parameters(), 3e-3)
for _ in range(args.epochs*2):
    for k in rng.permutation(len(graphs)):
        ids, a, c, nn_ = graphs[k]
        if not tr[ids[0]]: continue
        opt.zero_grad(); lossf(gnn(Xt[ids].to(DEV), a.to(DEV), c.to(DEV), nn_), torch.tensor(y[ids.numpy()], dtype=torch.float32, device=DEV)).backward(); opt.step()
gp = np.zeros(len(df))
gnn.eval()
with torch.no_grad():
    for ids,a,c,nn_ in graphs: gp[ids.numpy()] = torch.sigmoid(gnn(Xt[ids].to(DEV), a.to(DEV), c.to(DEV), nn_)).cpu().numpy()
keep("GraphSAGE", gp[va], gp[te])

# ---------- zero-day view: trained on benign traffic only ----------
ben = np.where(tr & (y==0))[0]
ae = nn.Sequential(nn.Linear(F,32), nn.ReLU(), nn.Linear(32,8), nn.ReLU(), nn.Linear(8,32), nn.ReLU(), nn.Linear(32,F)).to(DEV)
opt = torch.optim.Adam(ae.parameters(), 1e-3)
for _ in range(args.epochs):
    for b in torch.tensor(rng.permutation(ben)).split(512):
        x = Xt[b].to(DEV); opt.zero_grad(); ((ae(x)-x)**2).mean().backward(); opt.step()
iso = IsolationForest(n_estimators=100, random_state=42).fit(X[ben])
with torch.no_grad(): err = np.concatenate([((ae(b.to(DEV))-b.to(DEV))**2).mean(1).cpu().numpy() for b in Xt.split(8192)])
for name, s in [("Autoencoder", err), ("Isolation Forest", -iso.score_samples(X))]:
    ref = np.sort(s[va & (y==0)])                       # score = percentile among benign validation flows
    keep(name, np.searchsorted(ref, s[va])/len(ref), np.searchsorted(ref, s[te])/len(ref))

# ---------- fusion ----------
names = list(val_p); V = np.column_stack([val_p[k] for k in names]); T = np.column_stack([test_p[k] for k in names])
fusion = LogisticRegression(max_iter=1000).fit(V, y[va])
test_p["Fusion"] = fusion.predict_proba(T)[:,1]

# ---------- results ----------
zero = {"Autoencoder","Isolation Forest"}
thr = lambda k: 0.99 if k in zero else 0.5              # 0.99 = about 1% false alarms
lab = df.loc[te,"Label"].str.strip().values; rows, per = [], []
for k, pr in test_p.items():
    hit = (pr > thr(k)).astype(int)
    rows.append(dict(Model=k, Precision=precision_score(y[te],hit,zero_division=0), Recall=recall_score(y[te],hit), F1=f1_score(y[te],hit), PR_AUC=average_precision_score(y[te],pr)))
    for a in np.unique(lab[lab!="BENIGN"]): per.append(dict(Model=k, Attack=a, Detected=hit[lab==a].mean(), Flows=int((lab==a).sum())))
res = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False); print(res.round(4).to_string(index=False))
res.to_csv("artifacts/metrics.csv", index=False); pd.DataFrame(per).to_csv("artifacts/per_attack.csv", index=False)
# demo sample for the app
loc = np.where(te)[0]; pick = np.sort(rng.choice(len(loc), min(3000,len(loc)), replace=False))
s = df.iloc[loc[pick]][["Timestamp","Source IP","Destination IP","Label","block"]].reset_index(drop=True)
for k in test_p: s["p_"+k] = test_p[k][pick]
s.to_csv("artifacts/sample.csv", index=False)
contrib = ml["LightGBM"].predict(X[loc[pick]], pred_contrib=True)[:,:-1]  # SHAP values
pd.DataFrame(contrib, columns=feats).to_csv("artifacts/shap.csv", index=False)
