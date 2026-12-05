"""
Download posteriors for all events in data/bbh_events.csv
"""
import csv
import json
import requests
from hierarchical_bbh.config import POSTERIORS_DIR

# GWTC zenodo api urls for each release
urls = {
    "GWTC-2.1": "https://zenodo.org/api/records/6513631",
    "GWTC-3": "https://zenodo.org/api/records/8177023",
    "GWTC-4.1": "https://zenodo.org/api/records/20275769",
    "GWTC-5.0 p1": "https://zenodo.org/api/records/20348005",
    "GWTC-5.0 p2": "https://zenodo.org/api/records/20348006",
}

def list_files(url):
    r = requests.get(url + "/files")
    if r.status_code != 200:
        raise RuntimeError(f"Failed to list files for {url}: {r.status_code}")
    return [(f["key"], f["size"]) for f in r.json()["entries"]]

files = {name: list_files(url) for name, url in urls.items()}

for name, file in files.items():
    print(f"{name}: {len(file)} files") # this sums to 440 but includes NS, and cosmo/no cosmo

def is_pe(key):
    k = key.lower()
    return k.endswith((".h5", ".hdf5")) and "nocosmo" not in k and "skymap" not in k and "pesummarytable" not in k

# our confident bbh events, from LVK popsummary
bbh_events = list(csv.DictReader(open("data/bbh_events.csv")))

rows = []
missing = []

for event in bbh_events:
    id = event['event']
    # grab pe files for each event
    match = [(release, k, size) for release, release_files in files.items()
             for k, size in release_files if id in k and is_pe(k)]
    if len(match) == 0:
        missing.append(id)
        print(f"{id} has no matches in any release")
        continue
    if len(match) > 1:
        print(f"{id} has multiple matches: {len(match)} {match}")
        match = match[0] # just take the first one
    release, key, size = match[0]
    url = f"{urls[release]}/files/{key}/content"
    rows.append([id, event["sample_id"], release, key, size, url])

with open("data/posteriors/pe_data.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["event", "sample_id", "release", "key", "size", "url"])
    w.writerows(rows)

print(f"Matched {len(rows)}/{len(bbh_events)}; total {sum(r[4] for r in rows)/1e9:.1f} GB")
print("by release:", {r: sum(1 for x in rows if x[2] == r) for r in urls.keys()})
print("missing:", missing)


# download pe files for each event
rows = list(csv.DictReader(open(POSTERIORS_DIR / "pe_data.csv")))

for i, row in enumerate(rows, 1):
    out = POSTERIORS_DIR / row["key"]
    size = int(row["size"])

    # skip files already downloaded
    if out.exists() and out.stat().st_size == size:
        continue

    print(f"[{i}/{len(rows)}] {row['event']}  ({size / 1e6:.0f} MB)")

    tmp = out.with_name(out.name + ".part")
    with requests.get(row["url"], stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)

    if tmp.stat().st_size != size:
        raise RuntimeError(f"{row['event']}: got {tmp.stat().st_size} bytes, expected {size}")
    tmp.rename(out)
