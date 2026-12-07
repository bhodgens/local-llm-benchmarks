import csv, sys, glob
def parse(path, tag):
    for fn in glob.glob(path):
        rows=list(csv.reader(open(fn)))
        if not rows: continue
        hdr=rows[0]; d=[dict(zip(hdr,r)) for r in rows[1:]]
        for r in d:
            pp=r["n_prompt"]; ng=r["n_gen"]
            test="pp"+pp if pp!="0" else "tg"+ng
            print("%s|%s|ub%s|%s|%.2f|%.2f" % (tag, test, r["n_ubatch"], r["model_filename"].split("/")[-1][:20], float(r["avg_ts"]), float(r["stddev_ts"])))
for a in sys.argv[1:]:
    tag, path = a.split("=",1)
    parse(path, tag)
