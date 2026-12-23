# Hibiscus development iterations

The experimental GPT-OSS fine-tuning line uses **Hibiscus Dev.1**, **Hibiscus Dev.2**, **Hibiscus Dev.3**, and so on. These are development iterations, not stable model releases or version numbers for the upstream GPT-OSS model.

| Display label | Historical run identifier | Training status | Record |
| --- | --- | --- | --- |
| Hibiscus Dev.1 | gpt-oss-v1 / smoke-v1 | Completed; 10 optimization steps | [Dev.1 files](gpt-oss-v1/) |
| Hibiscus Dev.2 | gpt-oss-v2 / smoke-v2 | Completed; 15 additional optimization steps; experimental, not promoted | [Dev.2 run manifest](gpt-oss-v2/run-2026-12-23.json) |
| Hibiscus Dev.3 | Not assigned | Not trained | Pending future approved training |

## Naming and preservation

- Advance the integer label only once a new development training iteration has a verified checkpoint and recorded outcome. Use the next label for the planned run, without claiming completion before verification.
- Keep historical directory names, archive filenames, hashes, identifiers and links unchanged. Display labels are aliases; there is no checkpoint duplication or weight conversion associated with renaming.
- Keep all adapter weights and private storage location details outside this public experiment index.
- A Dev label does not imply model quality improvement. Compare held-out outcomes and retain rollback checkpoints; promote a stable model separately after its quality gates pass.
