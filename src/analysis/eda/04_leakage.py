import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
gt=pd.read_parquet(f'{D}/train_ground_truth.parquet')
s2=pd.read_parquet(f'{D}/train_source2.parquet',columns=['entity_id']); s2['row']=np.arange(len(s2))
s1=pd.read_parquet(f'{D}/train_source1.parquet',columns=['entity_id']); s1['row']=np.arange(len(s1))
rows2=s2.set_index('entity_id').row
g=gt.sample(200000,random_state=0)
ex=g.assign(m=g.matched_entity_ids.str.split(',')).explode('m')
ex=ex[ex.m.str.startswith('S2-',na=False)].copy()
ex['r']=ex.m.map(rows2); ex['num']=ex.m.str[3:].astype(np.int64)
multi=ex.groupby('source1_entity_id').filter(lambda d:len(d)>=2)
d_row=multi.groupby('source1_entity_id').r.agg(lambda x:x.max()-x.min())
d_num=multi.groupby('source1_entity_id').num.agg(lambda x:x.max()-x.min())
rnd_row=np.abs(np.random.randint(0,len(s2),len(d_row))-np.random.randint(0,len(s2),len(d_row)))
print('S2 row-gap within cluster: median',d_row.median(),' random median',np.median(rnd_row))
print('S2 id-num gap within cluster: median',d_num.median(),' ids range', ex.num.min(), ex.num.max())
# S1 id vs its S2 ids / S1 row vs S2 rows
e2=ex.merge(s1.rename(columns={'entity_id':'source1_entity_id','row':'r1'}),on='source1_entity_id')
e2['n1']=e2.source1_entity_id.str[3:].astype(np.int64)
print('corr(S1 row, S2 row)=%.4f  corr(S1 idnum, S2 idnum)=%.4f'%(np.corrcoef(e2.r1,e2.r)[0,1],np.corrcoef(e2.n1,e2.num)[0,1]))
print('id digit lengths S1:',s1.entity_id.str.len().value_counts().head(3).to_dict())
# are ids shared across train/test namespaces?
t2=pd.read_parquet(f'{D}/test_source2.parquet',columns=['entity_id'])
print('train/test S2 id overlap:',len(set(t2.entity_id)&set(s2.entity_id)))
