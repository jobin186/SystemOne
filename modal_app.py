"""Private Modal CLI. No job starts merely by importing or preparing the project."""
from pathlib import Path
import re
import modal
from sob_contract import loads,dump

app=modal.App("system-one-sob-extractor")
im=(modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.7,<3","torchvision","transformers==5.11.0",
                 "accelerate>=1.9,<2","peft>=0.18,<1","bitsandbytes>=0.48,<1",
                 "pillow>=10,<13","jsonschema>=4.23,<5")
    .env({"HF_HOME":"/store/hf","TOKENIZERS_PARALLELISM":"false"})
    .add_local_python_source("sob_engine","sob_contract"))
vol=modal.Volume.from_name("system-one-sob-lab",create_if_missing=True)
MODES={"extract","evaluate","train","export"}
EVAL_SPLITS={"validation","test","image_holdout","audio_holdout"}

@app.function(
    image=im, gpu="L40S", cpu=4, memory=24576, timeout=7200,
    volumes={"/store": vol},
    secrets=[modal.Secret.from_name("huggingface")],
)
def compute(mode,dataset,run,steps,accum,split,limit,bf16,adapter,context_limit,output_limit,payload,row,requested_revision):
    import tempfile
    from sob_contract import diagnostic,read_jsonl,validate,write_jsonl
    from sob_engine import snapshot,adapter_metadata,load_for_eval,infer,score,train,export_merged
    if mode not in MODES or not all(re.fullmatch(r"[A-Za-z0-9_-]{1,60}",v) for v in (dataset,run,adapter) if v):
        raise ValueError("Invalid mode or run identifiers.")
    if not dataset or not run:raise ValueError("Missing dataset or run name.")
    root=Path("/store/datasets")/dataset
    checkpoint=Path("/store/adapters")/(adapter or run)
    if mode=="export":
        result=export_merged(checkpoint,Path("/store/exports")/run)
        vol.commit()
        return result
    quantized=not bf16
    if mode=="train" and adapter:
        raise ValueError("Choose a fresh --run; adapter continuation is not implemented.")
    if adapter:
        meta=adapter_metadata(checkpoint);revision=meta["revision"];count=meta["base_parameter_count"]
        if requested_revision and revision!=requested_revision:raise ValueError("Requested revision does not match adapter.")
    else:
        revision,count=snapshot(requested_revision or None)
    if mode=="train":
        if checkpoint.exists():raise ValueError("Adapter exists; choose a fresh --run.")
        result=train(read_jsonl(root/"train.jsonl"),root,checkpoint,steps,accum,context_limit,quantized,revision,count)
        vol.commit()
        return result
    if mode=="evaluate":
        if split not in EVAL_SPLITS:raise ValueError("Select an evaluation split, not train.")
        data=read_jsonl(root/f"{split}.jsonl")
        rows=data[:limit] if limit else data
        if not rows or any(r["split"]!=split for r in rows):raise ValueError("Empty or mismatched split.")
        file=Path("/store/results")/run/f"{split}.jsonl"
        if file.exists():raise ValueError("Result exists; choose a fresh --run.")
        results=list(score(rows,root,checkpoint if adapter else None,quantized,revision,context_limit,output_limit))
        write_jsonl(file,results)
        vol.commit()
        return {"path_in_volume":str(file.relative_to("/store")), "revision":revision,
                "quantized":quantized,"context_limit":context_limit,"summary":diagnostic(results)}
    model,p=load_for_eval(checkpoint if adapter else None,quantized,revision)
    with tempfile.TemporaryDirectory() as d:
        if payload:
            Path(d,"document.img").write_bytes(payload);row["image"]="document.img"
        text,_,_=infer(model,p,row,d,context_limit,output_limit)
    return validate(row["json_schema"],loads(text))

@app.local_entrypoint()
def main(mode:str="extract",dataset:str="sob",run:str="baseline-01",steps:int=1,accum:int=1,
         split:str="validation",limit:int=10,bf16:bool=False,adapter:str="",context_limit:int=0,
         output_limit:int=2048,image_path:str="",context_path:str="examples/invoice.txt",
         schema_path:str="examples/invoice.schema.json",
         question:str="Extract invoice number, total and line items.",out:str="",revision:str=""):
    from sob_contract import schema_validator
    if revision and not re.fullmatch(r"[0-9a-f]{40}",revision):raise ValueError("Use a full Hugging Face commit SHA.")
    if mode not in MODES or limit<0 or not 1<=steps<=300 or not 1<=accum<=32 or not 1<=output_limit<=8192:
        raise ValueError("Invalid mode or limits.")
    max_context=context_limit or (8192 if mode=="train" else 32768)
    if not 256<=max_context<=262144:
        raise ValueError("Context budget must be 256–262144 tokens including output.")
    if mode in ("evaluate","extract") and output_limit>=max_context:
        raise ValueError("Output budget must be smaller than the total context budget.")
    payload=b"";row={}
    if mode=="extract":
        if image_path:
            f=Path(image_path)
            if f.stat().st_size>10_000_000:raise ValueError("Image exceeds 10 MB.")
            payload=f.read_bytes()
        schema=loads(Path(schema_path).read_text(encoding="utf-8"));schema_validator(schema)
        context=Path(context_path).read_text(encoding="utf-8") if context_path else ""
        if not context.strip() and not payload:raise ValueError("Provide text or an image.")
        row={"context":context,"question":question,"json_schema":schema}
    if out and Path(out).exists():raise ValueError("Output file already exists.")
    result=compute.remote(mode,dataset,run,steps,accum,split,limit,bf16,adapter,max_context,output_limit,payload,row,revision)
    result=dump(result)+"\n"
    if out:
        with Path(out).open("x",encoding="utf-8") as f:f.write(result)
    else:print(result,end="")
