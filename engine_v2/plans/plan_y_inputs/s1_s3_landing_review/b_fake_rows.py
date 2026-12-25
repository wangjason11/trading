import sys, pandas as pd, glob, os
d = sys.argv[1]
p = [x for x in glob.glob(os.path.join(d, "*rk2-5_poi_zones.csv"))][0]
df = pd.read_csv(p, dtype=str, keep_default_na=False)
extra = df.iloc[[0, 1, 0, 1, 0]].copy()          # five bogus extra rows (copies), prices shifted on two of them
extra.iloc[0, df.columns.get_loc("top")] = "9.99999"
out = pd.concat([df, extra])
out.to_csv(p, index=False)
print("rows", len(df), "->", len(out))
