"""Download published SOB data and preserve its benchmark splits."""
import argparse
from itertools import islice
from pathlib import Path
from sob_contract import normalize, write_jsonl

REPO = "interfaze-ai/sob"
CONFIGS={"text":"default","image":"image","audio":"audio"}

def prepare(output,modalities,holdout,limit,load):
    splits={k:[] for k in ("train","validation","test","image_holdout","audio_holdout")}
    for modality in modalities:
        available=("train",) if modality != "text" else ("train","validation") + (("test",) if holdout else ())
        for split in available:
            if modality != "text" and not holdout:
                raise ValueError("Image and audio public splits are benchmark holdouts. Use --holdout.")
            rows=load(REPO,CONFIGS[modality],split=split,streaming=True)
            out=split if modality=="text" else f"{modality}_holdout"
            splits[out].extend(normalize(x,modality,out) for x in (islice(rows,limit) if limit else rows))
    seen={}
    for split,rows in splits.items():
        for row in rows:
            key=row["record_id"]
            if key in seen:
                raise ValueError(f"Duplicate record across/in splits: {seen[key]}, {split}")
            seen[key]=split
    for split,rows in splits.items():
        if rows:
            write_jsonl(output/f"{split}.jsonl",rows)
            print(f"{split}: {len(rows)} rows")
    return splits

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("sob-data"))
    p.add_argument("--modality",choices=CONFIGS,nargs="+",default=["text"])
    p.add_argument("--holdout",action="store_true",help="Include official benchmark holdouts. Never used for training.")
    p.add_argument("--limit-per-split",type=int,default=0)
    a=p.parse_args()
    if a.limit_per_split < 0:p.error("Limit cannot be negative.")
    from datasets import load_dataset
    prepare(a.out,a.modality,a.holdout,a.limit_per_split,load_dataset)
