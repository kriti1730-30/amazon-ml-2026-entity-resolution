"""Convert raw TSVs to Parquet (string-preserving: no NA coercion, no quote handling)."""
import os
def _root():                                   # repository root = first parent folder that contains src/
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    return d
ROOT = _root()

import pyarrow as pa, pyarrow.csv as pc, pyarrow.parquet as pq, os, time
SRC = os.environ.get("ER_DATA", os.path.join(ROOT, "student_resource", "dataset"))
DST = os.environ.get("ER_EDA_DIR", os.path.join(ROOT, "data_parquet"))
for split in ["train", "test"]:
    for f in sorted(os.listdir(os.path.join(SRC, split))):
        t0 = time.time()
        path = os.path.join(SRC, split, f)
        tbl = pc.read_csv(
            path,
            read_options=pc.ReadOptions(block_size=1 << 26),
            parse_options=pc.ParseOptions(delimiter="\t", quote_char=False, newlines_in_values=False),
            convert_options=pc.ConvertOptions(strings_can_be_null=False, quoted_strings_can_be_null=False,
                                              null_values=[], column_types=None, auto_dict_encode=False),
        )
        # force all columns to string
        tbl = tbl.cast(pa.schema([(c, pa.string()) for c in tbl.column_names]))
        out = os.path.join(DST, f.replace(".tsv", ".parquet"))
        pq.write_table(tbl, out, compression="zstd")
        print(f, tbl.num_rows, tbl.column_names, f"{time.time()-t0:.1f}s", os.path.getsize(out)//2**20, "MB")
