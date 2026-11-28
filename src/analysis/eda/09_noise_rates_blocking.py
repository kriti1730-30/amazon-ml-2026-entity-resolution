"""Per-copy noise-type rates (true pairs) + recall of candidate blocking keys. Sample of S1 entities."""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pandas as pd, numpy as np, re, pickle, unicodedata, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from collections import Counter
D=os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
gt=pq.read_table(f'{D}/train_ground_truth.parquet').to_pandas().sample(150000,random_state=1)
s1=pq.read_table(f'{D}/train_source1.parquet'); s1=s1.filter(pc.is_in(s1['entity_id'],pa.array(gt.source1_entity_id.values))).to_pandas().set_index('entity_id')
ex=gt.assign(m=gt.matched_entity_ids.str.split(',')).explode('m'); ex=ex[ex.m.str.len()>0]
ids=pa.array(ex.m.values)
o=pd.concat([pq.read_table(f'{D}/train_{s}.parquet').filter(lambda t:None) if False else pq.read_table(f'{D}/train_{s}.parquet',filters=[('entity_id','in',ex.m.tolist())]).to_pandas() for s in ['source2','source3']]).set_index('entity_id')
ex=ex.join(o,on='m').join(s1,on='source1_entity_id',rsuffix='_1')
print('pairs:',len(ex))
dic=pickle.load(open('translit_dict.pkl','rb')); dic={k:max(v,key=v.get) for k,v in dic.items()}
PUN=re.compile(r'[!-/:-@\[-`{-~]')
# Remove accents from Latin text (native-script text is left untouched).
def strip_acc(s): return ''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)) if s.isascii()==False and not re.search('[\u0900-\u0D7F]',s) else s
# Normalised name tokens: accents stripped, transliterated with the learned dictionary, lower-case.
def ntoks(s): return [dic.get(w,w).lower() for w in PUN.sub(' ',strip_acc(s)).split()]
NUM=re.compile(r'\d+')
# All numbers of an address (leading zeros removed).
def nums(a): return [x.lstrip('0') or '0' for x in NUM.findall(a)]
LEG=set('inc incorporated llc ltd limited pvt private corp corporation co company llp lp plc pc pllc sarl sas sa eurl sci the'.split())
IND=re.compile('[\u0900-\u0D7F]')
r={}
n1=[ntoks(x) for x in ex.business_name_1]; n2=[ntoks(x) for x in ex.business_name]
a1=[ntoks(x) for x in ex.business_address_1]; a2=[ntoks(x) for x in ex.business_address]
N=len(ex)
r['name: exact string']=np.mean(ex.business_name.values==ex.business_name_1.values)
r['name: equal ignoring case']=np.mean(ex.business_name.str.lower().values==ex.business_name_1.str.lower().values)
r['name: native script']=np.mean([bool(IND.search(x)) for x in ex.business_name])
r['name: same token multiset (after translit/acc/case)']=np.mean([sorted(a)==sorted(b) for a,b in zip(n1,n2)])
r['name: same tokens but reordered']=np.mean([sorted(a)==sorted(b) and a!=b for a,b in zip(n1,n2)])
r['name: core tokens equal (legal suffix ignored)']=np.mean([set(a)-LEG==set(b)-LEG for a,b in zip(n1,n2)])
r['name: domain/handle form']=np.mean(ex.business_name.str.contains(r'(?i)(\.com|www\.|\.in\b|^@)').values)
r['name: S2/S3 tokens subset of S1 (truncation/drop)']=np.mean([set(b)<set(a) for a,b in zip(n1,n2)])
r['addr: empty']=np.mean(ex.business_address.str.strip().values=='')
ne=ex.business_address.str.strip().values!=''
r['addr: exact string (non-empty)']=np.mean((ex.business_address.values==ex.business_address_1.values)[ne])
r['addr: same token multiset (non-empty)']=np.mean([sorted(a)==sorted(b) for a,b,k in zip(a1,a2,ne) if k])
n1s=[nums(x) for x in ex.business_address_1]; n2s=[nums(x) for x in ex.business_address]
r['addr: all S1 numbers present (non-empty)']=np.mean([set(a)<=set(b) for a,b,k in zip(n1s,n2s,ne) if k])
r['addr: first number equal (non-empty)']=np.mean([bool(a) and bool(b) and a[0]==b[0] for a,b,k in zip(n1s,n2s,ne) if k])
r['addr: any shared number (non-empty)']=np.mean([len(set(a)&set(b))>0 for a,b,k in zip(n1s,n2s,ne) if k])
r['addr: S1 has no number']=np.mean([len(a)==0 for a in n1s])
r['addr: contains "null"']=np.mean(ex.business_address.str.contains(r'(?i)\bnull\b').values)
for k,v in r.items(): print(f'  {k:55s} {v:.4f}')
for c in ['US','India']:
    m=(ex.country_1==c).values
    print(f'  [{c}] addr all-S1-numbers-present: {np.mean([set(a)<=set(b) for a,b,k,mm in zip(n1s,n2s,ne,m) if k and mm]):.4f}   name core equal: {np.mean([set(a)-LEG==set(b)-LEG for a,b,mm in zip(n1,n2,m) if mm]):.4f}')
# ---- Blocking key recall on TRUE pairs ----
print('\n=== Blocking-key recall on true pairs ===')
# Set of address numbers, used as a blocking key in the recall check.
def keyset_num(a): return set(nums(a))
k_num=[len(set(a)&set(b))>0 for a,b in zip(n1s,n2s)]
rare=Counter(w for t in a1 for w in set(t) if not w.isdigit())
k_street=[len({w for w in a if not w.isdigit() and rare[w]<50}&set(b))>0 for a,b in zip(a1,a2)]
k_name=[len((set(a)-LEG)&(set(b)-LEG))>0 for a,b in zip(n1,n2)]
k_name_pref=[len({w[:4] for w in set(a)-LEG}&{w[:4] for w in set(b)-LEG})>0 for a,b in zip(n1,n2)]
# Print one blocking-key recall figure.
def show(nm,arr): print(f'  {nm:60s} {np.mean(arr):.4f}')
show('shared address number',k_num); show('shared rare address token',k_street); show('shared core name token',k_name); show('shared core-name 4-char prefix',k_name_pref)
show('UNION num | rare-addr | name-prefix',np.array(k_num)|np.array(k_street)|np.array(k_name_pref))
show('UNION (num & name-prefix) | (rare-addr & name-prefix) | (num & rare-addr)',(np.array(k_num)&np.array(k_name_pref))|(np.array(k_street)&np.array(k_name_pref))|(np.array(k_num)&np.array(k_street)))
miss=~(np.array(k_num)|np.array(k_street)|np.array(k_name_pref))
print('\nexamples missed by all simple keys:')
print(ex[miss][['business_name_1','business_address_1','business_name','business_address']].head(12).to_string())
