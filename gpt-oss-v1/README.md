# Hibiscus GPT-OSS experiment V1

## State
- The existing Titanic tabular classifier and chat integration remain untouched. 10 candidate configurations were rerun on the existing 891 labeled training records, with five-fold stratified cross-validation. Random forest (depth=8): 84.173% exploratory CV, not independent test or competition score. Chat test suite: 4/4 passed.
- GPT-OSS 20B GGUF is an inference artifact, not the trainable checkpoint for this QLoRA recipe. No GPT-OSS weights have been trained or inferred in this experiment.
- This directory contains 60 freshly authored synthetic prompt/answer examples and 16 independently authored held-out checks (no exact duplicate prompts). No personal messages, competition labels, or credentials.
- Data and scoring audit tested successfully on Python 3.12. No GPU training was attempted.
- Run `python gpt-oss-v1/evaluate.py` to audit data. Only after safe inference is already running, optionally `python gpt-oss-v1/evaluate.py --model hibiscus-gpt-oss:20b --out baseline-v1.json`; runner refuses unloaded models and uses localhost only. Results are diagnostic exact/keyword checks, not broad benchmark.

## GPU pilot
Use the upstream [Unsloth GPT-OSS 20B notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/gpt-oss-%2820B%29-Fine-tuning.ipynb) for environment setup, preserving its licensing and dependency notices. Our `pilot.ipynb` provides the adapted data/model/config cells. Start with free GPU only. The author's QLoRA guide estimates 14 GB VRAM at short contexts; actual hardware needs vary. Colab free GPU availability is not guaranteed. Official setup uses training-compatible checkpoints from Hugging Face rather than the downloaded GGUF. Do not initiate paid usage or push files to any Hub. If insufficient free memory/resources, stop.

- LoRA rank 8, alpha 16, context 1024, 4-bit loading, one example/device, 4 accumulation steps, 10 optimizer steps, seed 3407, no external report or push.
- Save adapter, loss/log history, hyperparameters, and data hash; repeat with holdout without training on it. An actual run needs enough free GPU memory; do not claim completion based on the notebook alone.
- 60 sample pilot is deliberately small; expand diverse vetted examples before larger training.

Sources: [official Unsloth guide](https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune/tutorial-how-to-fine-tune-gpt-oss), [OpenAI Transformers/TRL recipe](https://developers.openai.com/cookbook/articles/gpt-oss/fine-tune-transfomers), [Hugging Face official recipes](https://github.com/huggingface/gpt-oss-recipes), [Ollama thinking API](https://docs.ollama.com/capabilities/thinking).