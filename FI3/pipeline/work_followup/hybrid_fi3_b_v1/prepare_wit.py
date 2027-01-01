"""Import English WIT reference captions from a new official training shard."""
import csv
import os
import gzip
import json
from pathlib import Path
from collections import Counter
import unicodedata
from generation import WIT, engine, source_id, legacy
from study import PREV, sha256_file, write_json, N, need, read_json

data = Path(os.environ.get("FI3_DATA_ROOT", "assets"))
folder = data/"FI3_WIT_v1"
name = "wit_v1.train.all-00001-of-00010.tsv.gz"
dest = folder/"FI3_en_independent_90000.jsonl"
prev = data/"WIT_v1_en_fresh_captions_230k.jsonl"
src = folder/name

def ident(url):
    return unicodedata.normalize("NFKC",source_id(url)).casefold()

def main():
    csv.field_size_limit(64*1024*1024)
    need(not dest.exists(), "New manifest already exists")
    cfg = legacy(data)
    texts = {engine.norm_text(x["caption"]) for x in cfg.latents_meta()+cfg.e0_prompts()}
    prior = set()
    capids = set()
    for row in read_json(PREV/"manifests/sources.json"):
        prior.add(ident(row["source_id"]))
        texts.add(engine.norm_text(row["caption"]))
        capids.add(row["caption_id"])
    with prev.open("r",encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            prior.add(ident(r["source_id"]))
            texts.add(engine.norm_text(r["caption"]))
            capids.add(r["caption_id"])
    ids = set()
    newtxt = set()
    stats = Counter()
    tmp = dest.with_suffix(".part")
    print("Prior IDs and texts",len(prior),len(texts),flush=True)
    with gzip.open(src,"rt",encoding="utf-8",newline="") as f, tmp.open("w",encoding="utf-8",newline="\n") as out:
        rows = csv.reader(f,delimiter="\t")
        h = next(rows)
        need(h[6]=="caption_reference_description" and h[2]=="image_url", "WIT schema")
        for i, row in enumerate(rows,1):
            if len(row)!=len(h) or row[0]!="en" or not row[1].startswith("https://en.wikipedia.org/"):
                continue
            caption = " ".join(row[6].split())
            key = engine.norm_text(caption)
            if not key or not row[2].startswith(("https://upload.wikimedia.org/","http://upload.wikimedia.org/")):
                continue
            sid = ident(row[2])
            if sid in prior or key in texts:
                stats["prior"]+=1
                continue
            if sid in ids or key in newtxt:
                stats["repeats"]+=1
                continue
            cid = f"train-00001:{i}"
            need(cid not in capids,"Duplicate caption identifier")
            ids.add(sid)
            newtxt.add(key)
            entry=dict(dataset=WIT, version="wit_v1",license="CC-BY-SA-3.0",source_id=row[2],
                       caption_id=cid,caption=caption,source_page_url=row[1])
            print(json.dumps(entry,ensure_ascii=False),file=out)
            if len(ids)%10000==0:print(i,len(ids),flush=True)
            if len(ids)==2*N:break
    need(len(ids)==len(newtxt)==2*N and ids.isdisjoint(prior) and newtxt.isdisjoint(texts),"Source count or overlap")
    tmp.rename(dest)
    report = dict(dataset="Google Research WIT v1", file="https://storage.googleapis.com/gresearch/wit/"+name,
                  source="https://github.com/google-research-datasets/wit",license="https://creativecommons.org/licenses/by-sa/3.0/",
                  selection="First 90000 distinct English reference captions, whitespace normalized, one per image, exclude old data",
                  prior_unique_urls=len(prior),prior_texts=len(texts),removed=dict(stats),last_row=i,selected=len(ids),
                  repeated_ids=0, repeated_captions=0, overlap_ids=0, overlap_texts=0,
                  manifest_sha256=sha256_file(dest), prior_sha256=sha256_file(prev))
    write_json(folder/"FI3_source_receipt.json",report)
    print(report)
if __name__=="__main__":
    main()
