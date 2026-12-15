# Ming Exam TTS Implementation Plan

**Goal:** Train and verify the seven specified Ming 0.5B comparison arms in the HSK domain on the original P1 180 rows and independent hard Chinese texts.

**Architecture:** Preserve the historical sound-head pilot. Add an independent study with rank-8 Qwen backbone LoRA, per-patch conditional flow replay and a configurable five-component reward. Run official SFT on selected RFT samples, then compare original, domain SFT, RFT, direct GROW, domain SFT + GROW, domain SFT + LoCA and domain SFT + DiffusionNFT.

**Tech Stack:** PyTorch CUDA BF16, Ming 0.5B upstream SFT, SenseVoice, Silero VAD, CAM++, MOS model, JSONL, WAV.

## Evidence to collect

- [x] Freeze the original P1 180 IDs, text, order and voice references, a separate authored hard suite, and at least 1,000 unique training prompts. Record normalized train/holdout overlap and input hashes.
- [x] Verify reward scores and local labels from real WAV, including ASR insertions/deletions and alignment-unavailable regions. Keep CER, similarity, CPM, timed pause accuracy, MOS and severe failures in the trial manifest.
- [x] Verify replay under the native 10-evaluation sampler and a real gradient into backbone LoRA. Checkpoint and reload inside a 24 GiB PyTorch allocator limit on the available GPU. Reference velocities use the matching frozen starting policy and identical inputs.
- [x] Run optimizer objectives through their native branches. Test GROW's signed advantages, LoCA's mean-preserving local labels and both thresholds, and the EMA behavior policy with positive/negative velocity branches for DiffusionNFT.
- [x] Run E0 and E1 with the exact same per-case conditioning and seeds. E1 used the existing A/B/C official-SFT adapters. The 216 paired samples, scorer/reference hashes, original P1 overlap and WAV headers passed verification. The baseline comparison is recorded separately from the full matrix.
- [x] Exercise the E2 collection and official SFT end to end in the engineering pilot, including adapter reload and generation on development texts.
- [x] Complete the full E2 rejection sampling, official SFT and common evaluation. The 1,050 prompts, 2,100 candidates, 723 retained WAVs, 67 upstream SFT updates and 216 evaluation records passed provenance and pairing checks.
- [ ] Run E3–E6 on the same training schedule, group size 4, rank 8 and 250 optimizer updates over 1,000 prompt groups per arm. Keep the first small GPU pilot separately from the full study.
- [ ] For every E0–E6 arm require a terminal job, an immutable config and hashed checkpoint when applicable. Evaluate all P1 and hard cases with common seeds and count failed rollouts. Compare across all five components and severe-error categories.
- [ ] Verify checkpoint reload, model and dataset hashes, completeness of the common evaluation coverage and the report. Deliver the study instructions, evidence and output paths.

## Files and execution

- `experiments/ming_hsk_rl/exam_rl/data.py` creates the frozen case manifests and records provenance.
- `experiments/ming_hsk_rl/exam_rl/reward.py` computes waveform metrics and local labels. `policy.py` implements differentiable Ming replay and frozen reference comparisons.
- `experiments/ming_hsk_rl/exam_rl/objectives.py` implements the three online objectives. `study.py` owns the training and evaluation commands, artifact persistence and the RFT collection stage.
- `experiments/ming_hsk_rl/tests` verifies edit timing and loss algebra, training partitions and frozen-backbone behavior.
- Run `python -m unittest discover -s tests` from `experiments/ming_hsk_rl` with the study interpreter. Then run the GPU pilot and full arms on `sg` from the reorganized `wyr~sgrz/experiments/rl-ming` directory.
