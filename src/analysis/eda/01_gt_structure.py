import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np
from collections import Counter
D = os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
gt = pd.read_parquet(f"{D}/train_ground_truth.parquet")
s1 = pd.read_parquet(f"{D}/train_source1.parquet", columns=["entity_id","country"])
s2 = pd.read_parquet(f"{D}/train_source2.parquet", columns=["entity_id","country"])
s3 = pd.read_parquet(f"{D}/train_source3.parquet", columns=["entity_id","country"])
print("S1 unique ids:", s1.entity_id.nunique(), "/", len(s1), "| S2:", s2.entity_id.nunique(), "/", len(s2), "| S3:", s3.entity_id.nunique(), "/", len(s3))
print("GT covers all S1?", set(gt.source1_entity_id)==set(s1.entity_id), "dup rows:", gt.source1_entity_id.duplicated().sum())

lists = gt.matched_entity_ids.str.split(",")
lists = lists.apply(lambda x: [i for i in x if i])
gt["n"] = lists.str.len()
gt["n2"] = lists.apply(lambda x: sum(i.startswith("S2-") for i in x))
gt["n3"] = lists.apply(lambda x: sum(i.startswith("S3-") for i in x))
gt = gt.merge(s1.rename(columns={"entity_id":"source1_entity_id"}), on="source1_entity_id")

print("\n=== Country distribution per source ===")
for nm, d in [("S1",s1),("S2",s2),("S3",s3)]:
    print(nm, d.country.value_counts(dropna=False).to_dict())

print("\n=== Singletons (no match) ===")
print("overall:", (gt.n==0).mean().round(4), " by country:", gt.groupby("country").apply(lambda g:(g.n==0).mean()).round(4).to_dict())

print("\n=== Total matches per S1 (n) distribution ===")
print(gt.n.value_counts().sort_index().to_dict())
print("\n=== joint (n2, n3) top 25 ===")
print(gt.groupby(["n2","n3"]).size().sort_values(ascending=False).head(25).to_string())
print("\n=== by country: mean n2, n3; frac with any S2, any S3 ===")
print(gt.groupby("country").agg(mean_n2=("n2","mean"), mean_n3=("n3","mean"), any_s2=("n2",lambda x:(x>0).mean()), any_s3=("n3",lambda x:(x>0).mean()), N=("n","size")).round(3))

# is it a partition? each S2/S3 id matched to at most one S1?
flat = [i for l in lists for i in l]
c = Counter(flat)
print("\nTotal matched ids:", len(flat), "unique:", len(c), "max times one id used:", max(c.values()))
m2 = sum(1 for i in c if i.startswith("S2-")); m3 = sum(1 for i in c if i.startswith("S3-"))
print(f"S2 ids matched to some S1: {m2} / {len(s2)} = {m2/len(s2):.3f}")
print(f"S3 ids matched to some S1: {m3} / {len(s3)} = {m3/len(s3):.3f}")
ids2 = set(s2.entity_id); ids3 = set(s3.entity_id)
print("GT ids not present in source files:", sum(1 for i in c if i not in ids2 and i not in ids3))

# unmatched S2/S3 country mix
um2 = s2[~s2.entity_id.isin(c.keys())]; um3 = s3[~s3.entity_id.isin(c.keys())]
print("\nUnmatched S2 country mix:", um2.country.value_counts(normalize=True).round(3).to_dict())
print("Unmatched S3 country mix:", um3.country.value_counts(normalize=True).round(3).to_dict())

# country consistency between S1 and its matches
cmap = pd.concat([s2,s3]).set_index("entity_id").country
ex = gt[["source1_entity_id","country"]].assign(m=lists).explode("m").dropna()
ex["mc"] = ex.m.map(cmap)
print("\nCountry agreement S1 vs matched record:", (ex.country==ex.mc).mean().round(5))
print(pd.crosstab(ex.country, ex.mc))

# test side
t1 = pd.read_parquet(f"{D}/test_source1.parquet", columns=["country"])
t2 = pd.read_parquet(f"{D}/test_source2.parquet", columns=["country"])
t3 = pd.read_parquet(f"{D}/test_source3.parquet", columns=["country"])
print("\n=== TEST country distribution ===")
for nm,d in [("T1",t1),("T2",t2),("T3",t3)]:
    print(nm, len(d), d.country.value_counts().to_dict())
print("\nRatio records per S1 (train): S2/S1=%.2f S3/S1=%.2f" % (len(s2)/len(s1), len(s3)/len(s1)))
print("Ratio records per S1 (test):  S2/S1=%.2f S3/S1=%.2f" % (len(t2)/len(t1), len(t3)/len(t1)))
for cc in ["US","India","France"]:
    a=(t1.country==cc).sum(); b=(t2.country==cc).sum(); d=(t3.country==cc).sum()
    if a: print(f"  test {cc}: S2/S1={b/a:.2f} S3/S1={d/a:.2f}")
for cc in ["US","India"]:
    a=(s1.country==cc).sum(); b=(s2.country==cc).sum(); d=(s3.country==cc).sum()
    print(f"  train {cc}: S2/S1={b/a:.2f} S3/S1={d/a:.2f}")
gt.to_parquet(os.path.join(D, "gt_counts.parquet"))
