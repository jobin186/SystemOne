"""Score saved model predictions without GPU or account access."""
import argparse
from pathlib import Path
from contract import evaluate, dump, loads

def main():
    p=argparse.ArgumentParser()
    p.add_argument("references",type=Path)
    p.add_argument("predictions",type=Path)
    a=p.parse_args()
    read=lambda f: [loads(s) for s in f.read_text(encoding="utf-8").splitlines() if s.strip()]
    refs=read(a.references)
    preds=read(a.predictions)
    byid={r["id"]:r["prediction"] for r in preds}
    ids={r["id"] for r in refs}
    if not refs or len(ids)!=len(refs) or len(byid)!=len(preds) or ids!=byid.keys():
        p.error("Need exactly one prediction per reference id.")
    print(dump(evaluate({**r,"prediction":byid[r["id"]]} for r in refs)))

if __name__ == "__main__":
    main()
