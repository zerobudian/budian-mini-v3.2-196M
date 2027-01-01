# 5090 run

The AutoDL data directory is /root/autodl-tmp/v32. Run commands from there with /root/miniconda3/bin on PATH. Source files are in the run root. The nested mm-pretrain-345m folder supplies the tokenizer and frozen manifest.

- Check packing.log, train.log, df -h . and nvidia-smi. The verified marker requires every input in the frozen manifest to pass SHA-256. The separate sft.sha covers all SFT assets.
- prepare.py builds packed/*.bin as little-endian uint16. Never start duplicate packers. Preserve raw files and token shards until the run finishes.
- bash launch.sh takes an exclusive lock, checks SFT, smoke test markers and verified, then starts or resumes train.py from last.pt. Run inside tmux or with nohup. Never run smoke or probe scripts alongside production training.
- PT uses one shuffled pass, 14/18 knowledge layers on 19 of 20 text updates until the last 10%, then all layers. Vision updates use full depth. Soft router mixtures have sampled budgets of 1–3 iterations for PT and 2 for SFT. Validation includes the router penalty. There is no measured full-depth control or assurance of a 5% relative loss bound.
- Most batches are 2K. Some late batches use 8K and 32K. No 128K performance claim. Images use 256 patches. Exclude uncaptioned records without OCR. SFT uses assistant labels, dropout 0.05 and overlapping chunks for long chats. Maximum two passes, stopping on validation regression.
- pretrain.pt is the BF16-autocast run's FP32 master state. sft-best.pt is written only on validation improvement. Checkpoints are replaced atomically at roughly five-minute intervals. No QAT.
- probe.json contains private image metadata. Exclude it, sft.sha, datasets, logs and weights from public packaging pending review.

## Optimized run

The current optimized entry point is sprint.py. It patches the block, gate and cross entropy implementations before running train_async.py. It needs fastblock.py, normtune.py, tune.py, snapshot_pin.py, kernels.py, model.py and data.py. The original optimized.py is the synchronous fallback. Do not rerun historical switch scripts because they target one specific process. Check health.log, train.log and pipeline.lock before any restart. Keep ulimit -Sn at least 8192. Use the same plan and dataset on restart. Checkpoints contain the index of the next text update.

The pinned CPU snapshot waits for the previous write before reusing buffers. The training loop checks write failures, and the final checkpoint and SFT transitions block until committed. The first snapshot allocates buffers. Pinned buffers are local to the process.

## cuBLASLt variant

The tunedlt.py entry uses sprint.py with four linear projections specialized for contiguous aligned BF16 batches of 16,384 tokens. Other sizes retain the existing path. The selected algorithms depend on the RTX 5090 and cuBLASLt version. Run bash build-lt.sh in a stopped training directory before deploying on a fresh instance. It builds lt.so and runs verifylt.py. Repeat the block timings and gradient checks after a library or GPU change. The training process must run from the directory containing lt.so. Use bash resume-lt.sh to resume the tuned version. The fallback is bash resume-sprint.sh.

Read the last PT line and the timestamped health log to verify liveness. Throughput in the last PT column is cumulative since the most recent restart and treats a unit as 16,384 text tokens. Compute a steady rate over several hundred steps after warmup. The final 32K batches contain two units each and require separate accounting.

## 32K selective recomputation

The length.py entry imports join.py and longprofile.py and retains the tunedlt.py projections. It changes only the 32K pretraining checkpoint path at batch size one. Keep global attention activations and early local blocks, and recompute the FFN of the remaining local blocks. At step 14848 verify_long.py compared warmed forward and backward including loss on one real batch. Full checkpointing took 655 ms, selective took 534 ms with 22.1 GiB allocated. Loss was equal and relative gradient norm difference was 0.00175. Use bash resume-length.sh for this version. The old whole-block path is available through resume-lt.sh.

## Fused update

The quick.py entry calls train_update.py with optfused.py on top of the length.py setup. It expects exactly one AdamW group, FP32 parameters and states, betas (0.9, 0.95), epsilon 1e-8, decay 0.1 and global clip norm 1.0. Revert to resume-length.sh if changing these settings. The first update of fresh state uses torch.optim.AdamW. After verifying the checkpoint and runtime, resume with bash resume-quick.sh. Latent evaluations are independent of the trainer. See LATENT.md.

## Tied embedding gradient

The current entry is united.py using train_tied.py and tied.py. It combines the input embedding gradient and output matrix gradient with FP32 scatter-add. Repeated indices use atomic additions, so floating-point roundoff can differ between runs. Existing parameter and optimizer keys remain unchanged. Use bash resume-united.sh after confirming the environment and a stopped process. The fallback is resume-quick.sh. For SFT, all 2,112 training pieces fit without full activation recomputation. A synthetic 8,704-token image and text test with dropout and optimizer updates peaked at 9.56 GiB allocated. Validation uses the original tied-weight path.

## Long vision batches

The paired.py entry uses train_paired.py and varvision.py. It preserves the order of images and targets while using cumulative sequence offsets and reset positions for variable-length causal FlashAttention. The final alignment segment is isolated from the real samples. Use it only for pretraining image batches with maximum sequence length over 512 and at least 30% fewer positions. The auxiliary router mean includes fewer padding positions, so it is not numerically identical to dense padding. The language targets and image patch counts are unchanged. Both directions of the sample isolation test passed. The fallback is resume-united.sh and the current entry uses resume-paired.sh.
