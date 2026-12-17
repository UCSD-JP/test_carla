# mk_queue_list.py SRC_XML OUT_DIR ROUTE... : queue.xml / queue.tsv / manifest.json for a fixed route list (same form as go_1215b.sh makes)
import sys, copy, json, os, hashlib, xml.etree.ElementTree as ET
src, out, pick = sys.argv[1], sys.argv[2], sys.argv[3:]
byid = {r.get("id"): r for r in ET.parse(src).getroot().iter("route")}; root = ET.Element("routes")
for i in pick: root.append(copy.deepcopy(byid[i]))
ET.ElementTree(root).write(f"{out}/queue.xml")
with open(f"{out}/queue.tsv", "w") as f:
    f.write("qi\troute\ttown\tn_wp\n")
    for q, i in enumerate(pick): f.write(f"{q}\t{i}\t{byid[i].get('town')}\t{len(list(byid[i].iter('position')))}\n")
json.dump(dict(source_xml=os.path.abspath(src), source_md5=hashlib.md5(open(src, "rb").read()).hexdigest(), seed="fixed list", n=len(pick), routes=pick), open(f"{out}/manifest.json", "w"), indent=1)
print(f"{len(pick)} routes: {[(i, byid[i].get('town')) for i in pick]}")
