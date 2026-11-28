import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pyarrow.parquet as pq, pyarrow.compute as pc, pandas as pd, numpy as np
D = os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
SCRIPTS = {"Devanagari":"\u0900-\u097F","Bengali":"\u0980-\u09FF","Gurmukhi":"\u0A00-\u0A7F","Gujarati":"\u0A80-\u0AFF",
           "Oriya":"\u0B00-\u0B7F","Tamil":"\u0B80-\u0BFF","Telugu":"\u0C00-\u0C7F","Kannada":"\u0C80-\u0CFF",
           "Malayalam":"\u0D00-\u0D7F","Arabic":"\u0600-\u06FF","LatinAccent":"\u00C0-\u024F"}
PATTERNS = {
 "empty":r"^\s*$", "has_null_tok":r"(?i)\bnull\b", "all_upper":r"^[^a-z]*[A-Z][^a-z]*$", "all_lower":r"^[^A-Z]*[a-z][^A-Z]*$",
 "domain":r"(?i)(www\.|\.com\b|\.in\b|\.co\b|\.net\b|\.org\b|\.fr\b)", "handle":r"@\w", "dba":r"(?i)\b(dba|d/b/a|t/a|trading as)\b",
 "pipe":r"\|", "paren":r"\(", "id_tag":r"(?i)\(id[:\s]", "leading_punct":"^\\s*[^\\w\\s\u0900-\u0DFF]",
 "honorific":r"(?i)^(mr|mrs|ms|dr|smt|shri|sri|m/s|messrs)\.?\s", "double_space":r"  ", "digits":r"\d", "hyphen":r"-",
}
rows=[]
for split, srcs in [("train",["source1","source2","source3"]),("test",["source1","source2","source3"])]:
    for s in srcs:
        t = pq.read_table(f"{D}/{split}_{s}.parquet")
        for country in pc.unique(t["country"]).to_pylist():
            sub = t.filter(pc.equal(t["country"], country))
            n = sub.num_rows
            for field in ["business_name","business_address"]:
                col = sub[field]
                r = {"split":split,"src":s[-1],"country":country,"field":field[9:],"N":n}
                for k,rg in SCRIPTS.items():
                    r[k] = round(pc.sum(pc.match_substring_regex(col, f"[{rg}]")).as_py()/n*100,2)
                for k,rg in PATTERNS.items():
                    r[k] = round(pc.sum(pc.match_substring_regex(col, rg)).as_py()/n*100,2)
                r["len_med"] = float(np.median(pc.utf8_length(col).to_numpy()))
                rows.append(r)
df = pd.DataFrame(rows)
pd.set_option("display.width",250); pd.set_option("display.max_columns",60)
df = df.loc[:, (df!=0).any(axis=0)]
for f in ["name","address"]:
    print(f"\n==================== {f.upper()} (% of records) ====================")
    print(df[df.field==f].drop(columns="field").to_string(index=False))
df.to_csv(os.path.join(D, "03_scripts_noise.csv"), index=False)
