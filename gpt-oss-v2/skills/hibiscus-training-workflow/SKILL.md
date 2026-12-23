---
name: hibiscus-training-workflow
description: Review and prepare Hibiscus model fine-tuning experiments, dataset manifests and independent evaluations. Never initiates compute or deploys automatically.
---

# Hibiscus training workflow

1. Clarify model version, task scope, budget and evaluation objective.
2. Inspect existing train and holdout manifests; use only appropriately licensed public or freshly authored non-private synthetic data.
3. Keep stratified task families separate between training and holdout. Check format with the actual tokenizer's Harmony template; never feed guessed control tokens or unverified reasoning traces.
4. Run offline audit and review near-duplicates; document source, version and hash. Fail closed on invalid data.
5. Prepare SFT configuration with completion-only loss and a small bounded pilot before considering larger training. Check a tokenized batch's labels first.
6. No GPU launch, upload, paid service, credential use or network exposure without explicit scope and approval. Verify persistent storage stays under 15 GB.
7. Compare base and adapter using paired blinded semantic rubrics and exact checks. Do not execute arbitrary model-generated code. Treat loss as a training metric only.
8. Save adapter and reproducibility manifest locally or in an approved private destination, verify bytes/hash, and stop the compute runtime after the work. Do not claim improvements based solely on training loss or small diagnostic samples.
9. DPO is a later stage only after SFT and human-validated preferences, with frozen independent test sets.

References: Hugging Face training skills, TRL, GPT-OSS recipes, Harmony, and Evaluate (links in phase2 README). This is a repository-contained workflow, not automatically installed, executed, or merged into the model weights.
