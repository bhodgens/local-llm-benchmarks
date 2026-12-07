import sqlite3, bisect
db = sqlite3.connect("/tmp/t3prof-100tok.sqlite")
names = dict(db.execute("select id,value from StringIds").fetchall())
g = db.execute("select start,end,correlationId,graphExecId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE order by start").fetchall()
rt = db.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
cap_begins = [r for r in rt if 'BeginCapture' in names.get(r[2],'') ]
ks = db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
gset = {x[2]: x for x in g}

# classify kernels: inside a graph GPU window?
gs = [x[0] for x in g]
def gi(t):
    i = bisect.bisect_right(gs, t) - 1
    return i if (i >= 0 and t < g[i][1]) else None
nin = sum(1 for k in ks if gi(k[0]) is not None)
print("kernels inside graph windows:", nin, "of", len(ks))

# interleave order of graph exec ids over time (sample first 60)
seq = [x[3] for x in g]
print("exec id sequence (first 40):", seq[:40])
import itertools
runs = [len(list(grp)) for _, grp in itertools.groupby(seq)]
print("run lengths between exec-id changes: n", len(runs), "mean", sum(runs)/len(runs), "max", max(runs))

# launches per exec id
from collections import Counter
c = Counter(seq)
print("launches per exec:", sorted(c.values())[-10:], "distinct:", len(c))

# gap histogram in decode region (mid 60%)
mid0 = ks[int(len(ks)*0.2)][0]; mid1 = ks[int(len(ks)*0.8)][1]
# build list of busy intervals in region incl graphs windows clipped
events = []
for st, en in ks:
    if gi(st) is None and st >= mid0 and en <= mid1:
        events.append((st, en, 'k'))
for st, en, cid, eid in g:
    if st >= mid0 and en <= mid1: events.append((st, en, 'g'))
events.sort()
tot = 0.0; gaps = 0.0; n = 0
prev_end = None
for st, en, kind in events:
    if prev_end is not None and st > prev_end:
        gaps += st - prev_end; n += 1
    if prev_end is None or st > prev_end:
        tot += en - st
        prev_end = en
    else:
        if en > prev_end: tot += en - prev_end; prev_end = en
span = mid1 - mid0
print(f"decode region span {span/1e6:.1f}ms busy {tot/1e6:.1f}ms idle {gaps/1e6:.1f}ms ({100*gaps/span:.0f}%) in {n} gaps")
print(f"graph windows busy {sum(e[1]-e[0] for e in events if e[2]=='g')/1e6:.1f}ms  eager busy {sum(e[1]-e[0] for e in events if e[2]=='k')/1e6:.1f}ms")

# largest idle gaps and what follows them
idle_ivs = []
prev_end = None
for st, en, kind in events:
    if prev_end is not None and st - prev_end > 200000:
        idle_ivs.append((prev_end, st - prev_end, kind))
    if prev_end is None or st > prev_end: prev_end = en
    else: prev_end = max(prev_end, en)
idle_ivs.sort(key=lambda x: -x[1])
print("top idle gaps (us, next event kind):", [(round(a/1e3), b) for _, a, b in idle_ivs[:12]])
print("sum gaps >100us:", round(sum(a for _, a, _ in idle_ivs if a > 100000)/1e3, 1), "us; >200us:", round(sum(a for _, a, _ in idle_ivs if a > 200000)/1e3,1))
