# Repository Safety & Engineering Rules

## Mandatory Cloud Training & Checkpoint Safety (Zero Data Loss)

These rules are **hard invariants** for all paid cloud GPU runs (Runpod, Lambda, Vast.ai, etc.) in this repository:

1. **Never rely solely on ephemeral pod disks for paid training runs.** Always attach a persistent **Network Volume** (e.g., `runpodctl network-volume create`) or push checkpoints off-pod (HuggingFace Hub / S3) as training progresses, so pod termination can never destroy trained weights.
2. **Never combine checkpoint download and `pod delete` in the same shell command or script.** Downloading weights and deleting a pod MUST always be **two separate tool calls / steps**.
3. **Verify downloaded weights locally before deleting any pod.** Before running `runpodctl pod delete <id>` (or any cloud termination command):
   - Confirm every expected checkpoint file exists locally with its full expected byte size (`ls -lh`).
   - Run a local Python load check (e.g., `torch.load` / `GeoFieldLM.load_checkpoint` / `mx.load`) verifying parameter count and zero corruption.
4. **Strict shell safety on all transfer commands:** Always use `set -euo pipefail`. Never use remote brace globs (`{a,b,c}`) in `scp` (macOS OpenSSH SFTP does not expand them) — use `rsync -avP`, `tar | ssh`, or explicit one-file-per-command `scp` calls.
5. **Confirm cost before provisioning:** Always quote live hourly price and total estimated cost before creating any billing cloud resource, and delete idle pods promptly *after* local checkpoint verification succeeds.
