"""Upload only explicitly selected, prepared public lab files to the Modal volume."""
import argparse
from pathlib import Path
import re

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--dataset",default="pii")
    a=p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",a.dataset):
        p.error("Invalid dataset name.")
    from engine import read_rows
    rows=[read_rows(a.data,s) for s in ("train","validation","test")]
    all_ids=[r["id"] for part in rows for r in part]
    if len(all_ids) != len(set(all_ids)):
        p.error("Record ids overlap across splits.")
    import modal
    volume=modal.Volume.from_name("qwen35-extraction-lab",create_if_missing=True)
    dest=f"/datasets/{a.dataset}"
    unique={r["image"] for part in rows for r in part}
    for file in unique:
        if file.parent != (a.data / "images").resolve():
            p.error("Expected images directly inside the data/images folder.")
    with volume.batch_upload() as b:
        for split in ("train","validation","test"):
            b.put_file(a.data/f"{split}.jsonl",f"{dest}/{split}.jsonl")
        for file in sorted(unique):
            b.put_file(file,f"{dest}/images/{file.name}")
    print(f"Uploaded {len(unique)} images to {dest}.")
