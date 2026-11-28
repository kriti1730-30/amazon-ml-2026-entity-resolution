import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc, sys
D = os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
gt = pd.read_parquet(f"{D}/train_ground_truth.parquet")
s1 = pd.read_parquet(f"{D}/train_source1.parquet").set_index("entity_id")
country = sys.argv[2] if len(sys.argv)>2 else None
if country: gt = gt[gt.source1_entity_id.map(s1.country)==country]
samp = gt.sample(12, random_state=int(rng.integers(1e9)))
ids = set(i for l in samp.matched_entity_ids for i in l.split(",") if i)
parts=[]
for s in ["train_source2","train_source3"]:
    t = pq.read_table(f"{D}/{s}.parquet", filters=[("entity_id","in",list(ids))]).to_pandas()
    parts.append(t)
other = pd.concat(parts).set_index("entity_id")
for _,r in samp.iterrows():
    a = s1.loc[r.source1_entity_id]
    print(f"\n### {r.source1_entity_id} [{a.country}]  S1: {a.business_name!r} | {a.business_address!r}")
    for i in sorted([i for i in r.matched_entity_ids.split(",") if i]):
        b = other.loc[i]
        print(f"   {i[:2]}: {b.business_name!r} | {b.business_address!r}")
