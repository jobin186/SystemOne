# Qwen3.5-9B | Image + JSON template → filled JSON

This standalone learning project uses one [Qwen3.5-9B multimodal model](https://huggingface.co/Qwen/Qwen3.5-9B), not the earlier 2B vision or text-only starter. Run the CLI from a Mac or Codex terminal; Modal does the GPU work. It is not connected to HMApp and does not deploy a public API.

## 1. What goes in and out

Input: an image and a JSON template that describes the fields to extract. Output: a separate filled JSON file containing the same keys and nesting. A template leaf can be null or a description string. A result leaf is the exact visible value as a string, or null for missing, unreadable or ambiguous fields. This v1 supports nested objects and one record per image; arrays, numerically typed leaves and multi-row register extraction are not supported.

See examples/guest.png, examples/template.json and examples/filled.json. The latter is hand-labeled, not a model prediction. The receipt and booking examples demonstrate different requested keys. Format validation alone does not establish accuracy. Malformed JSON is rejected rather than silently replaced with guessed values.

## 2. Local check (no account or credits needed)

From the unzipped project folder, with Python 3.11+:

    python3 -m unittest discover -s tests -v
    python3 evaluate_local.py examples/test.jsonl examples/demo-predictions.jsonl

The demo predictions are deliberately mocked: expect 3 valid outputs, 2 exact documents, and 10/11 correct fields. The one-digit phone error is intentional.

## 3. Connect your Mac/Codex terminal to Modal

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-local.txt
    modal setup

The commands in the next sections use your Modal account. An L40S is requested (4-bit QLoRA by default, BF16 computation). It downloads base weights on the first run. Cost and GPU fit are not guaranteed; check billed usage after the first run. No GPU command was run in preparing this project.

### First real extraction (uses credits)

    modal run modal_app.py --mode extract --out filled-result.json

Custom input:

    modal run modal_app.py --mode extract --image-path ./my-photo.jpg --template-path ./my-template.json --out filled-result.json

Open filled-result.json only after a successful command. Use synthetic inputs until you have permission to send real images to Modal. Never commit API tokens or upload guest records without approval.

## 4. Prepare the public training source, then do one train step

    python prepare.py --out data
    python upload_synthetic.py --data data --dataset pii

The [Synthetic PII Dataset Toolkit](https://huggingface.co/datasets/hussain-khalid/pii-dataset) publishes 200 synthetic documents (166 train, 19 validation, 15 test), CC0 per its dataset card. We use PERSON, PHONE, EMAIL and ADDRESS, request different field subsets across examples, retain publisher splits and treat competing values as null. The image paths and Parquet files are taken from [the docs folder](https://huggingface.co/datasets/hussain-khalid/pii-dataset/tree/main/docs). This public set is a pipeline test, not an HMApp benchmark. Its leaf labels do not cover our example room/date fields; to train on those, label your own synthetic or approved form examples.

    modal run modal_app.py --mode evaluate --dataset pii --split validation --limit 3 --out baseline-smoke.json
    modal run modal_app.py --mode train --dataset pii --steps 1 --accum 1 --run smoke-01
    modal run modal_app.py --mode evaluate --dataset pii --split validation --limit 3 --use-adapter --run smoke-01 --out adapter-smoke.json

Training uses an answer-only loss, language-side LoRA (rank 8) and a frozen vision encoder. Adapters and processor files are saved to the Modal volume, not published. Change run id for reruns; the launcher refuses to overwrite an existing adapter. If switches or APIs differ, inspect modal run modal_app.py --help. The smoke step checks whether training and adapter reload work; it does not establish quality.

## 5. Real evaluation

1. Use validation to tune. Keep test untouched until decisions are final. For HMApp, group by document/template before splitting; avoid copies, crops or near duplicates across splits.
2. Create JSONL rows with id, relative image, template and target. The final target keeps the keys and nesting and contains verified strings or nulls. Place PNGs/JPEGs in data/images and write train.jsonl, validation.jsonl and test.jsonl. Start with about 50 different held-out document photos, covering Malayalam/English, handwriting, blur/glare, absent fields and distractor numbers. Seed a few fields with leading zeros. Use fully synthetic photos for the initial lab.
3. Compare base and adapter with the **same** dataset, split, prompt, image resizing, quantization and decoding. For real comparison upload your authorized synthetic split under a distinct dataset name and use --split test without --limit. Try more than one field subset; keep all variants of an image in the same split.
4. Report valid JSON and shape, exact documents, exact fields and wrong fills on nulls with denominators. Check errors by field and photo condition. Look at completely missed fields as well as wrong guesses. Raw exact match intentionally does not erase punctuation or normalize phone formatting.
5. Do not use training loss, the three mock examples, or the small public test as a business readiness score. Staff should verify extracted values before importing any booking.

References: [Transformers Qwen3.5 API](https://huggingface.co/docs/transformers/v5.11.0/model_doc/qwen3_5) · [Modal GPU support](https://modal.com/docs/guide/gpu) · [Volumes](https://modal.com/docs/guide/volumes) · [Modal pricing](https://modal.com/pricing).

**Verification at handoff:** 8 offline unit tests, mock scoring and Python syntax checks passed. Live Hugging Face download, Modal image build, GPU memory, model outputs, and training have not been verified end to end.
