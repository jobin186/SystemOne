"""Construct deterministic retrieval checks near a tokenizer-specific input budget."""
import argparse
from pathlib import Path
from sob_contract import prompt,write_jsonl

MODEL="Qwen/Qwen3.5-4B"
FILLER="Archive note: an unrelated record was checked, approved, and placed in storage. No invoice fields are recorded here.\n"

def make_probe(target_tokens,position,measure):
    if position not in {"start","middle","end"}:raise ValueError("Invalid target position.")
    value={"start":"EX-P031","middle":"EX-P057","end":"EX-P092"}[position]
    row={"record_id":f"synthetic-{target_tokens}-{position}","source_id":f"synthetic-{target_tokens}-{position}",
         "question":"Extract the exact invoice number for BLUE EXAMPLE from its invoice record.",
         "json_schema":{"type":"object","properties":{"invoice_number":{"type":"string"}},
                        "required":["invoice_number"],"additionalProperties":False},
         "reference":{"invoice_number":value},"modality":"text","split":"test",
         "difficulty":"medium","schema_complexity":"medium"}
    signal=f"\nINVOICE RECORD: BLUE EXAMPLE. Invoice number: {value}.\n"
    def build(n):
        i={"start":0,"middle":n//2,"end":n}[position]
        row["context"]=FILLER*i+signal+FILLER*(n-i)
        return measure(prompt(row))
    if build(0)>target_tokens:raise ValueError("Target too short for base prompt.")
    left,right=0,1
    while build(right)<=target_tokens:
        left,right=right,right*2
    while right-left>1:
        mid=(left+right)//2
        if build(mid)<=target_tokens:left=mid
        else:right=mid
    row["prompt_tokens_excluding_chat_overhead"]=build(left)
    return row

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--target",type=int,default=32000,help="Prompt tokens only; leave headroom for chat wrapper and output.")
    p.add_argument("--out",type=Path,default=Path("runs/long-probe.jsonl"))
    a=p.parse_args()
    if not 256<=a.target<=260000:p.error("Use 256–260000 prompt tokens.")
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(MODEL)
    write_jsonl(a.out,[make_probe(a.target,pos,lambda s:len(t.encode(s,add_special_tokens=False,verbose=False)))
                     for pos in ("start","middle","end")])
    print("Wrote",a.out)
