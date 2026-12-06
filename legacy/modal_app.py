"""CLI-only Modal app. No endpoint, credentials, or public data uploads."""
import json, re
from pathlib import Path
import modal

app = modal.App("qwen35-json-extractor")
image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.7,<3","transformers==5.11.0","accelerate>=1.9,<2",
                 "peft>=0.18,<1","bitsandbytes>=0.48,<1","pillow>=10,<13")
    .env({"HF_HOME":"/store/hf","TOKENIZERS_PARALLELISM":"false"})
    .add_local_python_source("engine","contract"))
store = modal.Volume.from_name("qwen35-extraction-lab",create_if_missing=True)

@app.function(image=image,gpu="L40S",cpu=4,memory=24576,timeout=3600,volumes={"/store":store})
def compute(mode, dataset, run, steps, accum, split, limit, bf16, use_adapter, image_bytes, template):
    from engine import train, score, predict_model, infer
    from contract import canonical, loads
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",s) for s in (dataset,run)):
        raise ValueError("Dataset and run names must be letters, digits, _ or -.")
    root = Path("/store/datasets") / dataset
    adapter = Path("/store/adapters") / run
    if mode == "train":
        if adapter.exists():
            raise ValueError("Run already exists. Choose a fresh --run.")
        result = train(root,adapter,steps,accum,not bf16)
        store.commit()
        return result
    if mode == "evaluate":
        return score(root,split,adapter if use_adapter else None,limit,not bf16)
    if mode == "extract":
        import tempfile
        m,p = predict_model(adapter if use_adapter else None,not bf16)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"document.img"; f.write_bytes(image_bytes)
            raw = infer(m,p,f,template)
        return canonical(template,loads(raw))
    raise ValueError("Unknown mode.")

@app.local_entrypoint()
def main(mode: str = "extract", dataset: str = "pii", run: str = "pilot-01",
         steps: int = 1, accum: int = 1, split: str = "validation",
         limit: int = 0, bf16: bool = False, use_adapter: bool = False,
         image_path: str = "examples/guest.png", template_path: str = "examples/template.json",
         out: str = ""):
    from contract import validate_template, loads
    if mode not in {"extract","train","evaluate"} or split not in {"validation","test"}:
        raise ValueError("Use extract, train, or evaluate; evaluation uses validation or test.")
    if not 1 <= steps <= 200 or not 1 <= accum <= 16 or limit < 0:
        raise ValueError("Use 1–200 training steps, 1–16 accumulation, and nonnegative limit.")
    payload, template = b"", None
    if mode == "extract":
        f = Path(image_path)
        if f.stat().st_size > 10_000_000:
            raise ValueError("For this lab select an image under 10 MB.")
        template = validate_template(loads(Path(template_path).read_text(encoding="utf-8")))
        payload = f.read_bytes()
    result = compute.remote(mode,dataset,run,steps,accum,split,limit,bf16,use_adapter,payload,template)
    text = json.dumps(result,ensure_ascii=False,indent=2)
    if out:
        Path(out).write_text(text+"\n",encoding="utf-8")
        print(f"Saved {out}")
    else:
        print(text)
