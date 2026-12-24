# Hibiscus Dev.3 candidate: natural Chinese conversation

**Offline data preparation only. Dev.3 is a proposed iteration, not a completed checkpoint or release.** The public branch's Dev.2 run completed 15 optimizer steps and reported exploratory results for 7/14 holdouts. It regressed on an earlier budget fact (100 became 200); it was not promoted. Recheck the original base, Dev.1 and Dev.2 against the same frozen prompts and choose the predecessor *before* approving any new run. Do not automatically continue a worse adapter.

## What we borrow and what we do not

[OmniDimen-2-20B-Emotion](https://huggingface.co/OmniDimen/OmniDimen-2-20B-Emotion) is an MIT-licensed full GPT-OSS-20B fine-tune focused on emotional understanding and emotionally aware generation. Its author notes that this specialization may reduce broader ability. It is an architectural comparison, not our model's data or identity. No OmniDimen weight, response, persona, private chat, personal record or example text is copied into this candidate. No compatible independently released LoRA was established. The final Qwen-based OmniDimen-e is a different architecture and is not a drop-in adapter for GPT-OSS. Here, spoken-chat quality means short, context-aware conversational **text**; audio recognition and speech synthesis are application features, not learned from this text corpus.

## Data and evaluation

- 24 independently authored fictional dialogue records: 6 emotion, 6 context continuity, 6 natural everyday conversation, 6 preference/style/safety. The model should identify feelings without guessing motives, respect listening-only preferences, acknowledge uncertainty, preserve amounts and corrections, and speak naturally without fabricated experience or promises of permanent availability.
- 18 deterministic Dev.2 training-only replay samples: 3 each code, math, tool use, factual uncertainty, instructions, and safety. No old or new holdout is used for training. A total of 42 SFT examples is only a diagnostic pilot, not a diverse production corpus.
- 16 new holdout prompts (12 dialogue, 2 code, 2 math) plus 14 Dev.2 rubric regression prompts. Also score the original 16 Dev.1 holdouts separately with the existing evaluator. This explicitly covers amount retention, scope, preference changes and code/math. Public prompts are not durable private benchmarks; create a newly authored frozen private synthetic set before any larger training.
- Run `python gpt-oss-dev3/audit.py` before training. Export to a new local file with `python gpt-oss-dev3/audit.py --sft-output dev3-sft.jsonl --combined-holdout dev3-review-prompts.jsonl`. Exports the final assistant response as completion and never the evaluation material. SHA-256s and lexical overlap are reported, but a human still reviews semantic independence.
- Generate complete final answers on each reference and candidate with the same model-compatible Harmony template, deterministic configuration and enough final token space. No truncated response is a pass. Store only IDs and final text as JSONL; never expose hidden reasoning or private chat. For each frozen comparison, use `python gpt-oss-dev3/review_dev3.py blind reference.jsonl candidate.jsonl review.json key.json`; keep key hidden and fill each three binary rubric items plus critical-failure flag. Then `python gpt-oss-dev3/review_dev3.py report review.json key.json`. Review the two code tasks and their specified tests; never execute unreviewed generated code. The gate requires more paired wins than losses on dialogue, no critical failures, no preserved-item regression, no exact answer regression, and a correct existing budget holdout. Passing is diagnostic, not proof of broad improvement. Compare the proposed candidate independently against the original base and the chosen predecessor.
- Do not promote based on loss. When a score regresses, keep the prior adapter and improve data; if needed derive a new pilot and freeze its evaluation protocol first.

## Bounded training proposal (not performed)

Keep the original training-compatible GPT-OSS quantized checkpoint and its verified adapter archive; do not train directly from the deployment GGUF. Reuse the rank-8/alpha-16 completion-only recipe, batch=1, gradient accumulation=4, max length=1024, seed=3407, a cautious learning rate such as 5e-5, no more than 10 optimizer steps for this 42-record pilot. Use the checkpoint's actual chat template, verify the labels on a real tokenized batch (-100 prompt masking, nonempty completion), use a new optimizer explicitly rather than claiming exact resume, and check memory before starting. Require explicit compute approval; save only adapter and exact provenance/hashes to a private approved location. Do not upload or release model weights; do not launch GPU resources as part of this preparation.

## Storage constraints and model comparison

The earlier measured total of base GGUF and existing two adapter artifacts was 12,905,958,546 bytes (~12.906 GB, decimal), with 12.1096 GB of that from the deployment base. Verify current storage before acting; these are last recorded figures, not a live Drive quota.

| Optional source | Approximate additional persistent storage | Total with last recorded base and adapters | Use |
| --- | ---: | ---: | --- |
| No extra weights (recommended) | negligible synthetic data | 12.906 GB | keep under 15 GB local budget; existing training checkpoint/cache separate |
| [Third-party OmniDimen Q4_K_S GGUF](https://huggingface.co/mradermacher/OmniDimen-2-20B-Emotion-i1-GGUF) | 14.8 GB | 27.706 GB | separate inference reference in private Drive; not a LoRA or training checkpoint |
| Full OmniDimen safetensors | ~41.9 GB | 54.806 GB | fits a 60 GB project allocation with ~5.194 GB remaining before temporary cache, extra checkpoints, or quota usage; not suitable for local 15 GB run |
| Both references simultaneously | ~56.7 GB | 69.606 GB | exceeds 60 GB; avoid |

A 14.8 GB model file almost consumes a 15 GB disk allowance alone and requires additional RAM/KV cache at runtime; it is not evidence of adequate 16 GB RAM. Full-model fine-tuning needs much more memory and temporary storage than its file size. Use the compact independent adapter route first. Do not download any reference weights or allocate paid resources without explicit approval.
