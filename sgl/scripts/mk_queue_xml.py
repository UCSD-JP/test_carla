"""Route queue for the natural-end queue runs (task #22, window 2026-12-13): the Bench2Drive 220 routes in a fixed seeded order,
first N of them. The same file is the queue of every layout (D16, U16, U24), so every run gets the same routes in the same order.
Writes <out>/queue.xml (routes in queue order), <out>/queue.tsv (qi, route, town, n_wp) and <out>/manifest.json (source XML
and md5, seed, N, route ids in order). Standard library.
usage: python3 -I mk_queue_xml.py <bench2drive220.xml> <out_dir> [N=48] [seed=b2d-queue-1213]"""
import sys, os, json, copy, random, hashlib, xml.etree.ElementTree as ET
src, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 48; seed = sys.argv[4] if len(sys.argv) > 4 else "b2d-queue-1213"
os.makedirs(out, exist_ok=True)
routes = list(ET.parse(src).getroot().iter("route")); ids = sorted(r.get("id") for r in routes); byid = {r.get("id"): r for r in routes}
random.Random(seed).shuffle(ids); pick = ids[:N]
root = ET.Element("routes")
for i in pick: root.append(copy.deepcopy(byid[i]))
ET.ElementTree(root).write(f"{out}/queue.xml")
with open(f"{out}/queue.tsv", "w") as f:
    f.write("qi\troute\ttown\tn_wp\n")
    for q, i in enumerate(pick): f.write(f"{q}\t{i}\t{byid[i].get('town')}\t{len(list(byid[i].iter('position')))}\n")
json.dump(dict(source_xml=os.path.abspath(src), source_md5=hashlib.md5(open(src, "rb").read()).hexdigest(), seed=seed, n=N, routes=pick),
          open(f"{out}/manifest.json", "w"), indent=1)
towns = {}
for i in pick: towns[byid[i].get("town")] = towns.get(byid[i].get("town"), 0) + 1
print(f"{N} of {len(ids)} routes, seed {seed}; towns {dict(sorted(towns.items()))}")
