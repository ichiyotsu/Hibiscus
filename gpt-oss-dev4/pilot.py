"""Bounded Dev.4 QLoRA candidate. Only run on already-authorized included T4; no remote jobs."""
import argparse, gc, hashlib, importlib.metadata, inspect, json, os, random, re, shutil, subprocess, time, zipfile
from pathlib import Path
from audit import audit, write_new

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
# Fixed before generation. Full independent rubric comparison remains required.
PILOT_IDS=("d4-hold-01","d4-hold-04","d4-hold-10","d4-hold-13",
           "d4-hold-16","d4-hold-19","d4-hold-22","p2-hold-1")
BASE="unsloth/gpt-oss-20b"
VERSIONS={"unsloth":"2026.12.14","unsloth_zoo":"2026.12.11","transformers":"5.18.0",
          "trl":"1.20.0","bitsandbytes":"0.51.0","datasets":"4.8.5"}
def need(condition, message):
    if not condition: raise RuntimeError(message)

def sha(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def final_channel(decoded):
    # Require an explicit final channel and terminator. Never return hidden reasoning.
    m=re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|<\|end\|>)",decoded,re.S)
    if not m: return "", True
    value=m.group(1).strip()
    if not value or "<|" in value: return "",True
    return value,False

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--expected-commit",required=True)
    ap.add_argument("--session-start-epoch",type=float,required=True)
    ap.add_argument("--confirm-included-t4",action="store_true")
    ap.add_argument("--max-steps",type=int,default=20)
    args=ap.parse_args()
    need(args.confirm_included_t4,"Explicit confirmation of existing included T4 quota required")
    need(1<=args.max_steps<=20,"bounded max steps is 20")
    need(re.fullmatch(r"[0-9a-f]{40}",args.expected_commit),"pin exact source commit")
    head=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    need(head==args.expected_commit,"source commit mismatch")
    need(not args.output.exists(),"no overwrite")
    budget=lambda: time.time()-args.session_start_epoch
    def reserve(seconds=0):
        elapsed=budget()
        need(0<=elapsed<1200-seconds,"session time limit; stop and disconnect")
    reserve(300)
    data, sft, hold=audit(ROOT)
    need(data["sft_total"]==96,"unexpected dataset")
    for k,v in VERSIONS.items(): need(importlib.metadata.version(k)==v,"unexpected package: "+k)
    os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"]="1"
    os.environ["WANDB_MODE"]="disabled"
    import torch
    need(torch.cuda.is_available() and torch.cuda.device_count()==1,"not a single CUDA GPU")
    name=torch.cuda.get_device_name(0)
    need("T4" in name,"T4 only, verify quota before using another GPU")
    free,_=torch.cuda.mem_get_info()
    need(free>=14*2**30,"insufficient free VRAM")
    need(shutil.disk_usage(args.output.parent).free>=35_000_000_000,"need >=35 GB temporary disk")
    from huggingface_hub import HfApi
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset
    from transformers import TrainerCallback
    reserve(240)
    # Record and pin the public checkpoint snapshot, not a deployment GGUF.
    revision=HfApi(token=False).model_info(BASE,token=False,timeout=15).sha
    need(re.fullmatch(r"[0-9a-f]{40}",revision),"could not verify model revision")
    model,tok=FastLanguageModel.from_pretrained(model_name=BASE, revision=revision,
        max_seq_length=1024,dtype=None,load_in_4bit=True,full_finetuning=False)
    reserve(240)
    model=FastLanguageModel.get_peft_model(model,r=8,lora_alpha=16,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_dropout=0,bias="none",use_gradient_checkpointing="unsloth",random_state=3407)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    need(trainable==92454912,"unexpected trainable count")
    # All examples inspected before training; use the real model template.
    lengths=[]
    for row in sft:
        rendered=tok.apply_chat_template(row["prompt"]+row["completion"],tokenize=True,return_dict=False)
        lengths.append(len(rendered))
    need(max(lengths)<=1024,"completion would be truncated")
    output=args.output
    output.mkdir(exist_ok=False)
    selected={row["id"]:row for row in hold}
    need(set(PILOT_IDS)<=set(selected),"pilot holdout missing")
    records=[]
    def evaluate(label, reserve_seconds):
        FastLanguageModel.for_inference(model)
        for identifier in PILOT_IDS:
            if budget()>=1200-reserve_seconds: break
            row=selected[identifier]
            inputs=tok.apply_chat_template(row["messages"],add_generation_prompt=True,
                return_tensors="pt",return_dict=True,reasoning_effort="low").to(model.device)
            with torch.inference_mode():
                ids=model.generate(**inputs,max_new_tokens=512,do_sample=False,max_time=35)
            new=ids[0][inputs["input_ids"].shape[-1]:]
            text=tok.decode(new,skip_special_tokens=False)
            final,truncated=final_channel(text)
            rec={"model":label,"id":identifier,"final":final,"truncated":truncated}
            records.append(rec)
            # Do not write any hidden analysis or unreviewed tool calls.
            print(label,identifier,"complete" if not truncated else "incomplete",flush=True)
        (output/"heldout_results.json").write_text(json.dumps(
            {"scope":"bounded pilot; no promotion","selected":list(PILOT_IDS),"records":records},
            ensure_ascii=False,indent=2),encoding="utf-8")
    # Base reference on exactly the same frozen prompts, same decode setup.
    with model.disable_adapter(): evaluate("base",420)
    need(sum(r["model"]=="base" for r in records)==len(PILOT_IDS),"insufficient time for paired baseline")
    reserve(420)
    FastLanguageModel.for_training(model)
    rng=random.Random(3407)
    rng.shuffle(sft)
    settings=dict(per_device_train_batch_size=1,gradient_accumulation_steps=4,
      max_steps=args.max_steps,warmup_steps=2,learning_rate=7e-5,logging_steps=1,
      optim="adamw_8bit",weight_decay=.01,lr_scheduler_type="linear",seed=3407,
      output_dir=str(output/"logs"),report_to="none",push_to_hub=False,
      completion_only_loss=True,max_length=1024,packing=False,save_strategy="no")
    kwargs=dict(model=model,train_dataset=Dataset.from_list(sft),args=SFTConfig(**settings))
    kwargs["processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters else "tokenizer"]=tok
    trainer=SFTTrainer(**kwargs)
    # Inspect the real collator on multiple examples. All prompt tokens must precede supervised tokens.
    mask_samples=[]
    for i,batch in enumerate(trainer.get_train_dataloader()):
        labels=batch["labels"];valid=batch.get("attention_mask",torch.ones_like(labels)).bool()
        masked=(labels==-100)&valid; supervised=(labels!=-100)&valid
        for a,b in zip(masked,supervised):
            need(bool(a.any()) and bool(b.any()),"empty prompt/completion mask")
            need(int(torch.where(a)[0][-1])<int(torch.where(b)[0][0]),"prompt masking not a contiguous prefix")
        mask_samples.append([int(masked.sum()),int(supervised.sum())])
        if i>=7: break
    need(len(mask_samples)==8,"not enough mask checks")
    print("Mask samples", mask_samples, "max tokens",max(lengths),flush=True)
    # leave time for adapter saving and evaluation, stop at optimizer boundary.
    class Deadline(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if budget()>=900: control.should_training_stop=True
            return control
    trainer.add_callback(Deadline())
    reserve(300)
    stats=trainer.train()
    completed=trainer.state.global_step
    need(completed>0,"no completed training steps")
    trainer.save_model(str(output));tok.save_pretrained(str(output))
    meta={"status":"experimental candidate, not promoted","source_commit":head,"base":BASE,
          "base_revision":revision,"predecessor":"fresh base, no continuation of regressed adapter",
          "gpu":name,"training_rows":len(sft),"completed_steps":completed,
          "requested_steps":args.max_steps,"settings":settings,"software":VERSIONS,
          "data_audit":data,"trainable":trainable,"max_template_tokens":max(lengths),
          "completion_mask_samples":mask_samples,"metrics":stats.metrics,
          "loss_history":trainer.state.log_history,
          "adapter_sha256":sha(output/"adapter_model.safetensors")}
    (output/"training_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    del trainer;gc.collect();torch.cuda.empty_cache()
    evaluate("dev4",105)
    archive=output.with_suffix(".zip")
    allowed={"adapter_config.json","adapter_model.safetensors","tokenizer_config.json","tokenizer.json",
             "chat_template.jinja","README.md","training_metadata.json","heldout_results.json"}
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as z:
        for p in output.iterdir():
            if p.name in allowed and p.is_file(): z.write(p,p.name)
    need(archive.stat().st_size<800_000_000,"unexpected adapter archive size")
    print("Archive",archive.stat().st_size,sha(archive),
          "completed_steps",completed,"paired",sum(r["model"]=="dev4" for r in records),flush=True)
    # No cloud upload, no server publication; separate authorized private Drive backup.
if __name__=="__main__":main()
