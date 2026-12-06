"""Single-GPU Qwen3.5 multimodal baseline, answer-only LoRA, and weight export."""
from pathlib import Path
import random, time
from sob_contract import SYSTEM,dump,loads,prompt,validate,response
MODEL="Qwen/Qwen3.5-4B"
MAX_PARAMS=9_000_000_000
MAX_CONTEXT=262144

class ContextLimit(ValueError):
    pass

def snapshot(revision=None):
    from huggingface_hub import model_info, get_safetensors_metadata
    revision=model_info(MODEL,revision=revision).sha
    if not revision:raise RuntimeError("Missing immutable model revision.")
    meta=get_safetensors_metadata(MODEL,revision=revision)
    count=sum(meta.parameter_count.values())
    if not 0<count<=MAX_PARAMS:
        raise ValueError(f"Published checkpoint exceeds 9B or has missing parameter metadata: {count}")
    return revision,count

def load_model(quantized,revision):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU.")
    p=AutoProcessor.from_pretrained(MODEL,revision=revision)
    kw={"dtype":torch.bfloat16,"device_map":{"":0},"revision":revision}
    if quantized:
        kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True)
    return Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,**kw),p

def image_path(root,filename):
    root=Path(root).resolve(); f=(root/filename).resolve()
    if not f.is_relative_to(root) or f.stat().st_size>10_000_000:
        raise ValueError("Expected a local lab image under 10 MB.")
    return f

def encode(p,row,root):
    content=[]
    if row.get("image"):
        from PIL import Image,ImageOps
        with Image.open(image_path(root,row["image"])) as im:
            pixels=ImageOps.exif_transpose(im).convert("RGB")
            pixels.thumbnail((1600,1600))
        content.append({"type":"image","image":pixels})
    content.append({"type":"text","text":prompt(row)})
    messages=[{"role":"system","content":[{"type":"text","text":SYSTEM}]},
              {"role":"user","content":content}]
    return p.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
        enable_thinking=False,return_dict=True,return_tensors="pt")

def on_device(x,model):
    import torch
    x=x.to(model.device)
    if "pixel_values" in x:
        x["pixel_values"]=x["pixel_values"].to(torch.bfloat16)
    return x

def infer(model,p,row,root,max_context,max_output):
    import torch
    x=encode(p,row,root)
    n=x["input_ids"].shape[-1]
    if n+max_output>max_context:
        raise ContextLimit(f"{n} input + {max_output} output tokens exceed {max_context}.")
    x=on_device(x,model); model.eval()
    with torch.inference_mode():
        generated=model.generate(**x,max_new_tokens=max_output,do_sample=False,use_cache=True)
    ans=generated[0,n:]
    return p.tokenizer.decode(ans,skip_special_tokens=True).strip(),n,int(ans.numel())

def supervised_batch(p,row,root,model,max_context):
    import torch
    x=encode(p,row,root)
    start=x["input_ids"].size(1)
    target=dump(validate(row["json_schema"],row["reference"]))
    tok=p.tokenizer
    if tok.eos_token_id is None:raise RuntimeError("Missing EOS token.")
    answer=tok(target,add_special_tokens=False,return_tensors="pt")["input_ids"]
    tail=torch.cat((answer,answer.new_tensor([[tok.eos_token_id]])),dim=1)
    if start+tail.size(1)>max_context:
        raise ContextLimit("Training example is too long; it was not truncated.")
    x["input_ids"]=torch.cat((x["input_ids"],tail),dim=1)
    x["attention_mask"]=torch.cat((x["attention_mask"],torch.ones_like(tail)),dim=1)
    for k in ("mm_token_type_ids","token_type_ids"):
        if k in x:
            if x[k].size(1)!=start: raise RuntimeError("Unsupported token type shape.")
            x[k]=torch.cat((x[k],torch.zeros_like(tail)),dim=1)
    x["labels"]=x["input_ids"].clone()
    x["labels"][:,:start]=-100
    return on_device(x,model)

def train(rows,root,out,steps,accum,max_context,quantized,revision,count):
    import torch
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    if not rows or any(r.get("split")!="train" for r in rows):
        raise ValueError("Only rows marked as training material can be used to fit weights.")
    torch.manual_seed(42)
    model,p=load_model(quantized,revision)
    if quantized:
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    targets=[n for n,_ in model.named_modules() if ".language_model.layers." in "."+n and
             n.endswith((".q_proj",".k_proj",".v_proj",".o_proj",".gate_proj",".up_proj",".down_proj"))]
    if not targets:raise RuntimeError("No language-layer matches for LoRA.")
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
            target_modules=targets,task_type="CAUSAL_LM"))
    params=[p for p in model.parameters() if p.requires_grad]
    adapter_params=sum(p.numel() for p in params)
    if count+adapter_params>MAX_PARAMS:raise RuntimeError("Base and adapter exceed 9B.")
    opt=torch.optim.AdamW(params,lr=1e-4)
    order=list(range(len(rows))); rng=random.Random(42);rng.shuffle(order)
    skipped=cursor=0
    model.train()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        mean=0
        for _ in range(accum):
            for _ in range(len(rows)):
                r=rows[order[cursor%len(order)]]; cursor+=1
                try:
                    x=supervised_batch(p,r,root,model,max_context);break
                except ContextLimit:
                    skipped+=1
            else:
                raise ContextLimit("No record fits the training token budget.")
            loss=model(**x).loss
            if not torch.isfinite(loss):raise RuntimeError("Non-finite loss.")
            (loss/accum).backward()
            mean+=float(loss.detach())/accum
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        opt.step()
        print(f"Step {i+1}/{steps}, loss {mean:.4f}, over-length attempts skipped {skipped}",flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    p.save_pretrained(out);model.save_pretrained(out)
    meta={"base":MODEL,"revision":revision,"base_parameter_count":count,"adapter_parameters":adapter_params,
          "quantized":quantized,"steps":steps,"accumulation":accum,"train_context":max_context,
          "oversize_attempts_skipped":skipped,"peak_gib":round(torch.cuda.max_memory_allocated()/2**30,2)}
    (out/"experiment.json").write_text(dump(meta),encoding="utf-8")
    return meta

def adapter_metadata(adapter):
    m=loads((Path(adapter)/"experiment.json").read_text(encoding="utf-8"))
    if m["base"]!=MODEL:raise ValueError("Wrong base model for adapter.")
    return m

def load_for_eval(adapter,quantized,revision):
    if adapter:
        from peft import PeftModel
        m=adapter_metadata(adapter)
        if m["revision"]!=revision or m["quantized"]!=quantized:
            raise ValueError("Use the same model revision and quantization settings as training.")
    model,p=load_model(quantized,revision)
    if adapter:model=PeftModel.from_pretrained(model,str(adapter))
    return model,p

def score(rows,root,adapter,quantized,revision,max_context,max_output):
    model,p=load_for_eval(adapter,quantized,revision)
    model_name=f"{MODEL}@{revision[:8]}"+(f"+{Path(adapter).name}" if adapter else "")
    for row in rows:
        t=time.perf_counter(); raw=None; n=None; error=None
        try:
            raw,n,m=infer(model,p,row,root,max_context,max_output)
            if m==max_output:error="output_limit"
        except ContextLimit:
            error="context_limit"
        except RuntimeError as e:
            import torch
            if not isinstance(e,torch.cuda.OutOfMemoryError):raise
            torch.cuda.empty_cache()
            error="out_of_memory"
        yield response(row,model_name,raw,time.perf_counter()-t,error,n)

def export_merged(adapter,out):
    from peft import PeftModel
    m=adapter_metadata(adapter)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model,p=load_model(False,m["revision"])
    merged=PeftModel.from_pretrained(model,str(adapter)).merge_and_unload(safe_merge=True)
    merged.save_pretrained(out,safe_serialization=True,max_shard_size="4GB")
    p.save_pretrained(out)
    (out/"experiment.json").write_text(dump(m),encoding="utf-8")
    return {"checkpoint":str(out),"base_revision":m["revision"]}
