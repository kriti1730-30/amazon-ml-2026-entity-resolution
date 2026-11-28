import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re, pyarrow.parquet as pq
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
o=pd.read_parquet('micro_multi.parquet')
NUM=re.compile(r'\d+')
fn=lambda a:(NUM.findall(a) or [None])[0]
o['fn']=o.business_address.map(fn); o['fn1']=o.b_addr.map(fn)
o['src']=o.entity_id.str[:2]
d=o[(o.cat=='distractor')&(o.score>0.55)]
g=d.groupby(['best','fn']).agg(n=('entity_id','size'),srcs=('src',lambda x:''.join(sorted(set(x)))))
print('Distractor lookalikes grouped by (target S1, house number): copies per sibling:',g.n.value_counts().sort_index().to_dict())
print('   sources of sibling groups:',g.srcs.value_counts().to_dict())
print('   #distinct siblings per targeted S1:',g.reset_index().groupby('best').size().value_counts().sort_index().to_dict())
gt=pq.read_table(f'{D}/train_ground_truth.parquet').to_pandas().set_index('source1_entity_id')
tg=set(d.best)
t=o[o.cat=='true_top1'].groupby('best').size()
allS1=set(o.best)|set(t.index)
sing=[e for e in allS1 if gt.loc[e,'matched_entity_ids']=='']
print(f'\nS1 entities in blocks that are targeted by >=1 sibling: {np.mean([e in tg for e in allS1]):.3f}')
print(f'singletons targeted by sibling: {np.mean([e in tg for e in sing]):.3f}  (n={len(sing)})')
# How similar are sibling names vs true copies (char tfidf score)?
print('\nscore quantiles  true_top1:',o[o.cat=="true_top1"].score.quantile([.05,.25,.5,.75]).round(3).tolist(),
      '\n                 distractor:',o[o.cat=="distractor"].score.quantile([.05,.25,.5,.75,.95]).round(3).tolist())
# Are there distractors that are NOT siblings of any in-block S1 (low score)?
print('frac distractors with score<0.4 (unrelated entity, no S1 lookalike):', (o[o.cat=="distractor"].score<0.4).mean().round(3))
