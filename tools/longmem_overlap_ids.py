"""Which of the 64 long evaluation documents (shard 004) also occur in a training shard? Prints their positions."""
import sys, json, hashlib, pyarrow.parquet as pq
ev = json.load(open(sys.argv[1]))
t4 = pq.read_table(sys.argv[2], columns=["url", "text"])
pos = {}
for j, d in enumerate(ev):
    i = d["index"]
    u = t4.column("url")[i].as_py(); x = t4.column("text")[i].as_py()
    pos[j] = dict(index=i, url=u, full=hashlib.sha1(x.encode()).hexdigest(), head=hashlib.sha1(x[:2000].encode()).hexdigest())
del t4
byurl = {v["url"]: j for j, v in pos.items()}; byfull = {v["full"]: j for j, v in pos.items()}; byhead = {v["head"]: j for j, v in pos.items()}
out = {}
for sh in sys.argv[3:]:
    t = pq.read_table(sh, columns=["url", "text"])
    r = dict(same_url=[], same_text=[], same_head=[])
    for k, u in enumerate(t.column("url").to_pylist()):
        if u in byurl: r["same_url"].append([byurl[u], k])
    k = 0
    for b in t.column("text").chunks:
        for x in b.to_pylist():
            h = hashlib.sha1(x[:2000].encode()).hexdigest()
            if h in byhead:
                r["same_head"].append([byhead[h], k])
                f = hashlib.sha1(x.encode()).hexdigest()
                if f in byfull: r["same_text"].append([byfull[f], k])
            k += 1
    out[sh.split("/")[-1]] = r; print(sh.split("/")[-1], r, flush=True)
json.dump(out, open(sys.argv[1].replace("longdocs_urls.json", "overlap_ids.json"), "w"), indent=1)
