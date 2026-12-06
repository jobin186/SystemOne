# System One Extraction Challenge | Qwen3.5 + Modal

Adapted from the image-to-JSON starter. The original 9B learning kit is unchanged in **legacy/**; use the scripts at the top level for the challenge. No GitHub push, Hugging Face upload, registration, server deployment, or GPU job is performed by this kit unless you explicitly run the corresponding command.

## What changed

- **Model:** Qwen3.5-4B by default. It accepts text and images and advertises a native 262,144-token context. The guard checks the complete published Safetensors parameter count, including vision, plus trainable adapters against the 9B cap. Quantization lowers memory, not parameter count. The original model named 9B is not used here.
- **Input:** source context or a local document image (or both), a question, and a real Draft 7 JSON Schema. Output obeys nested keys, arrays and typed numbers/booleans/nulls. No stringifying numeric values, no silent schema repair, and no blind truncation.
- **Data:** published **interfaze-ai/sob**. Train only official text train rows by default. Validation is for development. Text test and public image/audio benchmark records are never used in training by this workflow. Public image and audio records are evaluated as **published OCR Markdown and transcripts** by this loader; this does not reproduce raw-image or raw-audio benchmarks. The separate example tests the image-input wiring. Use the organizer's specified source mode for the final submission; this model does not take raw audio.
- **Evaluation:** raw model outputs (including failures) are exported in the public scorer's record format using **validated_output** as the reference. The included diagnostic is not the official value score. Wall-clock p50/p95 is recorded separately. The API runner measures request start through complete response; direct Modal evaluation measures processing and generation inside the warm GPU worker, not cold-start or network time.
- **Submission:** train an answer-only adapter and export a standalone merged BF16 checkpoint with processor and tokenizer. Use the standard chat-completions interface to test the exported model. Submission upload is separate; verify any competition-specific loader and hosting requirements with the organizer.

References: [Challenge rules](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026) · [SOB dataset](https://huggingface.co/datasets/interfaze-ai/sob) · [Official scorer](https://github.com/InterfazeAI/sob) · [Model card and serving guide](https://huggingface.co/Qwen/Qwen3.5-4B).

## 1. Mac/Codex setup and CPU test

Python 3.11 or 3.12 recommended. Open this directory in Codex or a terminal.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-local.txt
    python -m unittest discover -s tests -v

The tests use synthetic rows and a loopback mock server. They validate the JSON contract, train/holdout separation, text/image API requests and failure handling. They do not measure model quality or require a Modal account.

## 2. Start with one real extraction on Modal

The following run starts an L40S container and uses credits. Model weights download on first run. Start with short inputs and keep GPU use within your own budget.

    modal setup
    modal run modal_app.py --mode extract --out invoice-result.json

Raw image instead of the OCR text example:

    modal run modal_app.py --mode extract --image-path examples/invoice.png --context-path "" --out image-result.json

Compare to examples/invoice.expected.json, a hand-labeled reference. The supplied receipt is fictitious.

## 3. Prepare SOB, compare baseline and adapter

    python prepare_sob.py --limit-per-split 100 --out sob-pilot
    python upload_data.py --data sob-pilot --dataset pilot
    modal run modal_app.py --mode evaluate --dataset pilot --split validation --limit 10 --run baseline-01

The baseline prints the immutable Hugging Face revision. To compare exactly the same checkpoint even if the Hub changes, use that full hash in the next command:

    modal run modal_app.py --mode train --dataset pilot --steps 1 --run smoke-01 --revision FULL_BASE_SHA
    modal run modal_app.py --mode evaluate --dataset pilot --split validation --limit 10 --adapter smoke-01 --run lora-smoke-01

Preparation skips and reports training rows whose published references violate their schemas. The per-split limit counts rows written. Evaluation splits retain published references and report any schema mismatches.

One step checks training and adapter load only. Start a fresh run with the full train split and more steps only once that works. Try short batches first; 8,192 tokens is the default training budget and too-long rows are skipped visibly, never truncated. Use fixed validation rows and the same precision, revision and decode limits. Add compute only if validation moves in the right direction.

Download and score the raw JSONL with the benchmark author's evaluator. Install Git separately if needed.

    mkdir -p runs
    modal volume get system-one-sob-lab /results/baseline-01/validation.jsonl runs/baseline-01.jsonl
    modal volume get system-one-sob-lab /results/lora-smoke-01/validation.jsonl runs/lora-smoke-01.jsonl
    git clone https://github.com/InterfazeAI/sob.git sob-upstream
    python score_official.py runs/baseline-01.jsonl --scorer sob-upstream/evaluate.py --modality text
    python score_official.py runs/lora-smoke-01.jsonl --scorer sob-upstream/evaluate.py --modality text

Record the scorer commit (git -C sob-upstream rev-parse HEAD), model SHA, input length, precision and GPU. Compare official **Value Accuracy** and separate p50/p95 latency, including failures. Extra request metrics are retained in the response files. Do not interpret this score as the private leaderboard.

To prepare a final holdout, use a fresh output folder and dataset name:

    python prepare_sob.py --modality text image audio --holdout --out sob-final

Keep test results out of tuning. Report OCR/image-derived and transcript/audio-derived runs as such rather than raw-modality scores. For your own licensed images, add an image path relative to the JSONL folder, with matching schema and verified reference; files must be under that folder and at most 10 MB. No real guest records are needed.

## 4. Long-context and submission

- Evaluate 8K → 32K → 128K → 262,144 **total** tokens as GPU memory permits. Pass --context-limit and reserve --output-limit inside it. Use long documents with known targets near the start, middle and end. Track the actual tokenizer counts, accuracy, time and memory failures. Setting the cap is not evidence that an L40S can run it. To generate synthetic start/middle/end probes using the 4B tokenizer (no model weights), install transformers==5.11.0 in your local environment and run:

      python make_long_probe.py --target 32000 --out runs/long-32k.jsonl

  Evaluate them with benchmark_api.py, allowing for chat-wrapper and output tokens. These are retrieval smoke checks, not representative challenge scores.
- Export to a new volume folder when ready:

      modal run modal_app.py --mode export --adapter smoke-01 --run merged-smoke-01
      modal volume get system-one-sob-lab /exports/merged-smoke-01 ./checkpoints/merged-smoke-01

- Serve the merged checkpoint on an NVIDIA machine with a Qwen3.5-supporting vLLM build (see the model card). Example on a private machine, starting at 32K:

      vllm serve ./checkpoints/merged-smoke-01 --served-model-name system-one --host 127.0.0.1 --port 8000 --max-model-len 32768

- From that machine or a secure tunnel, test the standard endpoint:

      python benchmark_api.py examples/invoice.jsonl --base-url http://127.0.0.1:8000/v1 --model system-one --limit 1 --out runs/api-smoke.jsonl --qwen-no-think

  The runner uses /v1/chat/completions. Add --constrain to test native JSON Schema enforcement only if supported by the target server; record setting separately. --qwen-no-think is optional and is specific to servers supporting chat_template_kwargs. If using an authorized remote endpoint, use HTTPS and provide its token in SOB_API_KEY, never in source code.
- Before uploading weights, benchmark the **merged** checkpoint itself with the same data and conditions, verify the full model parameter count and tokenizer files, and confirm the organizer can load your artifact. Keep outputs, credentials and private documents out of Git and any upload. GitHub tracks source; the challenge requests a Hugging Face weights link.

**Verified here:** offline tests and mocked chat-completions. **Not verified here:** live public dataset import, actual Modal GPU build/training, full-length throughput, public scorer execution, vLLM load, and contest submission. No paid run was started.
