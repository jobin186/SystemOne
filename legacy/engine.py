"""Single-GPU Qwen3.5-9B image extraction and answer-only LoRA SFT."""
from pathlib import Path
from contract import prompt, canonical, loads, dump, evaluate
MODEL = "Qwen/Qwen3.5-9B"

def load_model(quantized=True):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use the Modal CUDA launcher on a BF16-capable GPU.")
    p = AutoProcessor.from_pretrained(MODEL)
    kw = {"dtype":torch.bfloat16,"device_map":{"":0}}
    if quantized:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True)
    return Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, **kw), p

def encode(processor, image, template):
    from PIL import Image, ImageOps
    with Image.open(image) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1344,1344))
    msgs = [{"role":"user","content":[{"type":"image","image":im},
                                    {"type":"text","text":prompt(template)}]}]
    return processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt")

def infer(model, processor, image, template):
    import torch
    model.eval()
    x = encode(processor,image,template).to(model.device)
    if "pixel_values" in x:
        x["pixel_values"] = x["pixel_values"].to(model.dtype)
    with torch.inference_mode():
        result = model.generate(**x, do_sample=False, max_new_tokens=512)
    return processor.tokenizer.decode(result[0, x["input_ids"].shape[-1]:],
        skip_special_tokens=True).strip()

def supervised_batch(processor,image,template,target,device,dtype):
    import torch
    x = encode(processor,image,template).to(device)
    if "pixel_values" in x:
        x["pixel_values"] = x["pixel_values"].to(dtype)
    start = x["input_ids"].size(1)
    tok = processor.tokenizer
    answer = tok(dump(canonical(template,target)),add_special_tokens=False,
                 return_tensors="pt")["input_ids"].to(device)
    if tok.eos_token_id is None:
        raise RuntimeError("Qwen tokenizer does not define an end token.")
    tail = torch.cat((answer,answer.new_tensor([[tok.eos_token_id]])),dim=1)
    if not 1 < tail.size(1) <= 512:
        raise ValueError("Empty or oversized training target.")
    x["input_ids"] = torch.cat((x["input_ids"],tail),dim=1)
    x["attention_mask"] = torch.cat((x["attention_mask"],torch.ones_like(tail)),dim=1)
    for key in ("mm_token_type_ids","token_type_ids"):
        if key in x:
            if x[key].size(1) != start:
                raise RuntimeError(f"Unexpected {key} shape.")
            x[key] = torch.cat((x[key],torch.zeros_like(tail)),dim=1)
    x["labels"] = x["input_ids"].clone()
    x["labels"][:, :start] = -100
    return x

def read_rows(root, split):
    root = Path(root).resolve()
    rows = []
    for line in (root/f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = loads(line)
        r["image"] = (root/r["image"]).resolve()
        if not r["image"].is_relative_to(root) or not r["image"].is_file():
            raise ValueError(f"Invalid image path for record {r.get('id')}.")
        canonical(r["template"],r["target"])
        rows.append(r)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{split} split empty or duplicate ids.")
    return rows

def train(root, out, steps, accum=4, quantized=True):
    import random, torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    random.seed(42); torch.manual_seed(42)
    model, p = load_model(quantized)
    if quantized:
        model = prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    targets = [n for n,_ in model.named_modules() if ".language_model.layers." in "."+n and
               n.endswith((".q_proj",".k_proj",".v_proj",".o_proj",".gate_proj",".up_proj",".down_proj"))]
    if not targets:
        raise RuntimeError("Could not resolve language-only LoRA modules.")
    model = get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,
        target_modules=targets,task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable,lr=1e-4)
    rows = read_rows(root,"train")
    order = list(range(len(rows))); random.shuffle(order)
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        mean = 0
        for j in range(accum):
            n = step*accum+j
            if n and n % len(order) == 0:
                random.shuffle(order)
            r = rows[order[n % len(order)]]
            batch = supervised_batch(p,r["image"],r["template"],r["target"],model.device,torch.bfloat16)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            (loss/accum).backward()
            mean += loss.detach().float().item()/accum
        torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
        opt.step()
        print(f"step {step+1}/{steps} loss {mean:.4f}",flush=True)
    out = Path(out); out.mkdir(parents=True,exist_ok=False)
    model.save_pretrained(out)
    p.save_pretrained(out)
    (out/"experiment.json").write_text(dump({"base":MODEL,"quantized":quantized,
        "steps":steps,"gradient_accumulation":accum,"seed":42}),encoding="utf-8")
    return {"adapter":str(out),"peak_gib":round(torch.cuda.max_memory_allocated()/2**30,2)}

def predict_model(adapter=None, quantized=True):
    m,p = load_model(quantized)
    if adapter:
        from peft import PeftModel
        cfg = loads((Path(adapter)/"experiment.json").read_text(encoding="utf-8"))
        if cfg["base"] != MODEL or cfg["quantized"] != quantized:
            raise ValueError("Adapter and evaluation configuration do not match.")
        m = PeftModel.from_pretrained(m,adapter)
    return m,p

def score(root, split, adapter, limit, quantized):
    rows = read_rows(root,split)
    if limit:
        rows = rows[:limit]
    m,p = predict_model(adapter,quantized)
    return evaluate({**r,"prediction":infer(m,p,r["image"],r["template"])} for r in rows)
