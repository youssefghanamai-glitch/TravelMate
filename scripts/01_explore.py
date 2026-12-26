import urllib.request, urllib.parse, json, collections
UA={"User-Agent":"travelmate-student-project/1.0 (educational use)"}
def overpass(q, t=180):
    data = urllib.parse.urlencode({"data": q}).encode()
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=data, headers=UA)
    return json.loads(urllib.request.urlopen(req, timeout=t).read())
Q = """
[out:json][timeout:170];
area["ISO3166-1"="EG"]["admin_level"="2"]->.eg;
(
  nwr["tourism"~"^(attraction|museum|viewpoint|zoo|theme_park|gallery)$"]["name"](area.eg);
  nwr["historic"~"^(archaeological_site|monument|castle|fort|ruins|memorial)$"]["name"](area.eg);
  nwr["leisure"~"^(park|nature_reserve)$"]["name"]["wikidata"](area.eg);
);
out center tags;
"""
d = overpass(Q)
els = d["elements"]
print("total elements", len(els))
print(collections.Counter(e["tags"].get("tourism") or e["tags"].get("historic") or e["tags"].get("leisure") for e in els).most_common(20))
print("with wikidata", sum(1 for e in els if "wikidata" in e["tags"]))
print("with wikipedia", sum(1 for e in els if "wikipedia" in e["tags"]))
print("with name:ar", sum(1 for e in els if "name:ar" in e["tags"]))
json.dump(d, open("data/raw_osm_explore.json","w"), ensure_ascii=False)
