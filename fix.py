import re
s = open("train.py").read()
a = s.index('df["block"] = t.dt.floor'); b = s.index('drop = ["Flow ID"')
s = s[:a] + '''df["block"] = t.dt.floor("2min")
# stratified split: every attack type goes into train, val and test
kind = df["Label"].str.strip()
main = kind[kind != "BENIGN"].groupby(df["block"]).agg(lambda x: x.mode()[0])
info = pd.DataFrame({"size": df.groupby("block").size()})
info["kind"] = main.reindex(info.index).fillna("BENIGN")
frac = min(1, args.max_rows / len(df)); split = {}
for _, g in info.groupby("kind"):
    ids = rng.permutation(g.index.values)
    k = max(min(len(ids), 5), round(len(ids) * frac))
    for i, blk in enumerate(ids[:k]):
        split[blk] = ["train", "val", "test", "train", "train"][i % 5]
df = df[df.block.isin(list(split))].copy()
df["split"] = df.block.map(split)
''' + s[b:]
s = s.replace('"block","Fwd Header Length.1"]', '"block","split","Fwd Header Length.1"]')
a = s.index('blocks = rng.permutation(df.block.unique())'); b = s.index('for name, m in [("train",tr)')
s = s[:a] + 'tr, va, te = [(df.split == k).values for k in ("train", "val", "test")]\n' + s[b:]
open("train.py", "w").write(s)
a = open("app.py").read().replace("10-minute window", "2-minute window")
open("app.py", "w").write(a)
print("fixed")
