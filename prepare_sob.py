"""Download published SOB data and preserve its benchmark splits."""
import argparse
from pathlib import Path
from sys import stderr
from sob_contract import SchemaMismatch, normalize, validate, write_jsonl

REPO = "interfaze-ai/sob"
CONFIGS={"text":"default","image":"image","audio":"audio"}

def prepare(output,modalities,holdout,limit,load):
    splits={k:[] for k in ("train","validation","test","image_holdout","audio_holdout")}
    seen={}
    for modality in modalities:
        available=("train",) if modality != "text" else ("train","validation") + (("test",) if holdout else ())
        for split in available:
            if modality != "text" and not holdout:
                raise ValueError("Image and audio public splits are benchmark holdouts. Use --holdout.")
            rows=load(REPO,CONFIGS[modality],split=split,streaming=True)
            out=split if modality=="text" else f"{modality}_holdout"
            mismatches=0
            duplicates=0
            first_mismatch=None
            for source in rows:
                row=normalize(source,modality,out)
                key=row["record_id"]
                if key in seen:
                    if seen[key] != out:
                        raise ValueError(f"Duplicate record across/in splits: {seen[key]}, {out}")
                    duplicates+=1
                    continue
                try:
                    validate(row["json_schema"],row["reference"])
                except SchemaMismatch as exc:
                    mismatches+=1
                    if first_mismatch is None:
                        first_mismatch=f"{key}: {exc}"
                    if out=="train":
                        continue
                seen[key]=out
                splits[out].append(row)
                if limit and len(splits[out]) >= limit:
                    break
            if duplicates:
                print(f"{out}: skipped {duplicates} duplicate record IDs within the split",file=stderr)
            if mismatches:
                action="skipped" if out=="train" else "retained"
                print(f"{out}: {action} {mismatches} rows with schema-invalid references "
                      f"(first: {first_mismatch})",file=stderr)
            if out=="train" and mismatches and not splits[out]:
                raise ValueError("The training split contains no schema-valid references.")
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
    p.add_argument("--limit-per-split",type=int,default=0,help="Maximum rows written per split.")
    a=p.parse_args()
    if a.limit_per_split < 0:p.error("Limit cannot be negative.")
    from datasets import load_dataset
    prepare(a.out,a.modality,a.holdout,a.limit_per_split,load_dataset)
