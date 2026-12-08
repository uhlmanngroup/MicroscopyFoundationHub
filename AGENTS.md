# MicroscopyFoundationHub agent instructions

Read the shared rules in `../cats-research-playbook/AGENTS.md` before working on this project. Resolve this path from the MicroscopyFoundationHub repository root.

For a task covered by the Playbook, open the relevant `SKILL.md` under `../cats-research-playbook/skills/`. If the local Playbook is unavailable, ask Cat for its location.

Record project-specific decisions here once Cat approves them.

The Lucchi++ W&B smoke test uses the frozen DINOv3-L benchmark cell, repeat 1, and three epochs. W&B logging is opt-in and offline. Sync the smoke test's metrics to Cat's private project. Use the full five-seed runs for scientific comparisons.

`microvfm` provides the shared backbone adapters, segmentation heads, LoRA,
checkpoint loading, and model-side feature extraction. The benchmark owns
experiment settings and path resolution. Model jobs on ScienceCluster use the
existing Conda environment and the library Git revision pinned in
`slurm/lib/common.sh`.
