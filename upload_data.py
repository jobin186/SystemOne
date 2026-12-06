"""Explicitly upload prepared benchmark records to the Modal lab volume."""
import argparse,re
from pathlib import Path
from sob_contract import read_jsonl
from sob_engine import image_path
SPLITS=("train","validation","test","image_holdout","audio_holdout")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("sob-data"));p.add_argument("--dataset",default="sob")
    a=p.parse_args()
    if not re.fullmatch(r"[\w-]{1,60}",a.dataset,flags=re.ASCII):p.error("Invalid dataset name.")
    files={};ids=set()
    for split in SPLITS:
        f=a.data/f"{split}.jsonl"
        if not f.is_file():continue
        files[f.name]=f
        for r in read_jsonl(f):
            if r["split"]!=split or r["record_id"] in ids:p.error("Wrong split label or duplicate record ID.")
            ids.add(r["record_id"])
            if r.get("image"):
                im=image_path(a.data,r["image"]);files[im.relative_to(a.data.resolve()).as_posix()]=im
    if not ids:p.error("No rows to upload.")
    import modal
    v=modal.Volume.from_name("system-one-sob-lab",create_if_missing=True)
    with v.batch_upload() as b:
        for filename,source in files.items():
            b.put_file(source,f"/datasets/{a.dataset}/{filename}")
    print(f"Uploaded {len(ids)} rows in {len(files)} files.")
