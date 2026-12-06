"""Call the contest author's public SOB evaluator, not a reimplementation."""
import argparse,subprocess,sys
from pathlib import Path
from sob_contract import read_jsonl,diagnostic,dump

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("responses",type=Path);p.add_argument("--scorer",type=Path,required=True)
    p.add_argument("--modality",choices=["text","image","audio"],required=True)
    p.add_argument("--out",type=Path,default=Path("runs/official"))
    a=p.parse_args()
    if not a.scorer.is_file():p.error("Pass evaluate.py from the official InterfazeAI/sob checkout.")
    rows=read_jsonl(a.responses)
    if not rows or any(r["metadata"].get("modality")!=a.modality for r in rows):
        p.error("Expected one non-empty result file for the specified modality.")
    for r in rows:
        if not {"json_schema"}<=r["input"].keys() or not {"candidate_response","ground_truth"}<=r["output"].keys():
            p.error("Missing official scorer fields.")
    print("Local diagnostic (not the official score):",dump(diagnostic(rows)),flush=True)
    subprocess.run([sys.executable,str(a.scorer),str(a.responses),"--modality",a.modality,
                    "--output-root",str(a.out)],check=True)
