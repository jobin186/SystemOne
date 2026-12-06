"""Adapt the published HF dataset, preserving its splits; no GPU is needed."""
import argparse, shutil
from pathlib import Path
from contract import dump, canonical

CANDIDATES = {"PERSON":"name", "PHONE":"phone", "EMAIL":"email", "ADDRESS":"address"}
DESCRIPTIONS = {"name":"Person's full name", "phone":"Person's phone number",
                "email":"Person's email address","address":"Address as shown"}
REPO = "hussain-khalid/pii-dataset"

def convert(row, i):
    import json
    fields = row["fields"]
    if isinstance(fields, str):
        fields = json.loads(fields)
    chosen = list(CANDIDATES.values())
    # Deterministic variation across images, without putting sibling copies in other splits.
    n = 2 + i % 3
    chosen = (chosen[i % 4:] + chosen[:i % 4])[:n]
    out = {}
    for f in fields:
        key = CANDIDATES.get(f["label"])
        if key in chosen:
            out.setdefault(key, set()).add(f["text"])
    template = {k:DESCRIPTIONS[k] for k in chosen}
    target = {k:next(iter(out[k])) if len(out.get(k, ())) == 1 else None for k in chosen}
    return template, canonical(template, target)

def prepare(root, snapshot):
    import pyarrow.parquet as pq
    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"; images.mkdir(exist_ok=True)
    docs = snapshot / "docs"
    for split in ("train", "validation", "test"):
        lines = []
        paths = sorted(docs.glob(split+"-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"Missing {split} parquet under docs/")
        for path in paths:
            for row in pq.read_table(path).to_pylist():
                file = docs / "images" / Path(row["image"]).name
                if not file.is_file():
                    raise FileNotFoundError(file)
                shutil.copyfile(file, images/file.name)
                template, target = convert(row,len(lines))
                lines.append(dump({"id": row["id"],"image":f"images/{file.name}","template":template,"target":target}))
        (root/f"{split}.jsonl").write_text("\n".join(lines)+"\n",encoding="utf-8")
        print(f"{split}: {len(lines)} examples")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("data"))
    p.add_argument("--snapshot",type=Path)
    a=p.parse_args()
    if a.snapshot is None:
        from huggingface_hub import snapshot_download
        a.snapshot=Path(snapshot_download(REPO,repo_type="dataset",allow_patterns=["docs/*","docs/images/*"]))
    prepare(a.out,a.snapshot)
