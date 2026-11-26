# Missing paper cells from 20 October 2026

The eight benchmark cells each use training seeds 1–5 and split seeds 101–105.

- DINOv2-L DeepBacs triplet: frozen, LoRA, full fine-tuning
- OpenCLIP ViT-L-14 DeepBacs: LoRA on S. aureus, E. coli, B. subtilis, and their triplet
- DINOv2-L VNC/Drosophila: LoRA, replacing the earlier three-run estimate

The training outputs and summary are written under `scratch_root` in `configs/paths.yaml`.
The summary checks the seeds, tuning flags, backbone variants, and five evaluated
metrics per cell. It reports pooled and per-species IoU for the DeepBacs triplets.

Submit from the repository root on UZH ScienceCluster.

```bash
tag=2026-10-20_missing_paper
job=$(python -m scripts.benchmark submit --suite configs/benchmarks/missing_paper_20261020.yaml \
  --run-tag "$tag" --parallel 8)
RUN_TAG="$tag" sbatch --dependency="afterany:${job%%;*}" \
  slurm/summarize_missing_20261020.sbatch
```

The summary job writes `status.json` and `foreground_iou_mean_std.csv` under
`<scratch_root>/summaries/<tag>/`.

`status.json` is complete when all 40 runs have valid metrics. The summary
job records failed or missing runs in `problems`. For a fresh run, change
`tag` so the jobs write to new run directories.
