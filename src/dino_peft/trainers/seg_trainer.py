import json
import yaml
import torch
import torch.nn as nn
import monai
import inspect
from torch.utils.data import DataLoader, RandomSampler
import torch.nn.functional as F
from copy import deepcopy

from dino_peft.datasets.lucchi_seg import LucchiSegDataset
from dino_peft.datasets.droso_seg import DrosoSegDataset
from dino_peft.datasets.paired_dirs_seg import PairedDirsSegDataset
from dino_peft.datasets.pooled_ablation import select_training_subset, split_indices
from dino_peft.datasets.source_subset import resolve_source_subset
from dino_peft.utils.transforms import em_seg_transforms, em_seg_online_augment, denorm_imagenet
from dino_peft.utils.viz import colorize_mask
from dino_peft.utils.plots import save_triptych_grid
from dino_peft.backbones import (
    build_backbone,
    patch_tokens_to_grid,
    resolve_backbone_cfg,
    resolve_preprocess_cfg,
)
from dino_peft.models.lora import apply_peft, lora_parameters, resolve_full_finetune
from dino_peft.models.head_seg1x1 import SegHeadDeconv
from dino_peft.models.head_unet import UNetDecoder
from dino_peft.utils.paths import setup_run_dir, write_run_info, update_metrics
from dino_peft.utils.image_size import DEFAULT_IMG_SIZE_CFG
from dino_peft.utils.sample_groups import (
    infer_expected_group_count,
    infer_sample_grouping,
    select_balanced_preview_indices,
)
from dino_peft.config import load_config

def _filter_dataset_params(dataset_class, dataset_params: dict, dataset_type: str) -> dict:
    sig = inspect.signature(dataset_class.__init__)
    allowed = {
        name
        for name, p in sig.parameters.items()
        if name != "self" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    dropped = sorted(set(dataset_params) - allowed)
    if dropped:
        print(
            f"[SegTrainer] Ignoring unsupported dataset.params for type='{dataset_type}': {dropped}"
        )
    return {k: v for k, v in dataset_params.items() if k in allowed}


def pick_device(cfg_device: str | None):
    if cfg_device and cfg_device.lower() != "auto":
        return torch.device(cfg_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def _make_ce(class_weights, device):
    if class_weights is not None:
        w = torch.tensor(class_weights, dtype=torch.float32, device=device)
    else:
        w = None
    return nn.CrossEntropyLoss(weight=w)

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        p_fg = probs[:, 1, ...]
        t_fg = (target == 1).float()
        tp = (p_fg * t_fg).sum(dim=(1,2))
        fp = (p_fg * (1.0 - t_fg)).sum(dim=(1,2))
        fn = ((1.0 - p_fg) * t_fg).sum(dim=(1,2))
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1.0 - tversky.mean()

def build_criterion(cfg, device):
    loss_name = cfg.get("loss", "ce")
    if loss_name == "ce":
        return _make_ce(cfg.get("class_weights"), device)
    elif loss_name == "ce_tversky":
        ce = _make_ce(cfg.get("class_weights"), device)
        tv = TverskyLoss(
            alpha=cfg.get("tversky_alpha", 0.7),
            beta=cfg.get("tversky_beta", 0.3),
            eps=cfg.get("tversky_eps", 1e-6),
        )
        lam = float(cfg.get("tversky_weight", 0.6))
        def _crit(logits, target):
            return (1.0 - lam) * ce(logits, target) + lam * tv(logits, target)
        return _crit
    elif loss_name == "dice":
        return monai.losses.DiceLoss(softmax=True, to_onehot_y=True, include_background=True)
    else:
        raise ValueError(f"Unknown loss: {loss_name}")

class SegTrainer:
    def __init__(self, cfg_path: str):
        # -------- config ----------
        self.cfg = load_config(cfg_path)

        self.data_augmentation = bool(self.cfg.get("data_augmentation", False))
        self.cfg["data_augmentation"] = self.data_augmentation
        self.data_augmentation_prob = float(self.cfg.get("data_augmentation_prob", 0.5))
        self.data_augmentation_prob = float(min(max(self.data_augmentation_prob, 0.0), 1.0))
        self.cfg["data_augmentation_prob"] = self.data_augmentation_prob
        self.clahe_norm = bool(self.cfg.get("clahe_norm", False))
        self.cfg["clahe_norm"] = self.clahe_norm
        self.aug_shift_percent = 0.05
        self.aug_policy = {
            "enabled": self.data_augmentation,
            "mode": "online_batch",
            "prob": self.data_augmentation_prob,
            "order": "flip_then_shift",
            "flip_axes": "random_h_v_hv",
            "shift_percent": self.aug_shift_percent,
            "image_border": "reflect",
            "mask_fill": 0,
        }

        self.modality = str(self.cfg.get("modality", "em")).strip().lower() or "em"
        self.cfg["modality"] = self.modality
        self.center_crop_size = int(
            self.cfg.get("center_crop_size", self.cfg.get("deepbacs_center_crop_size", 448))
        )
        if self.center_crop_size <= 0:
            raise ValueError(
                f"center_crop_size must be positive, got {self.center_crop_size}"
            )
        self.cfg["center_crop_size"] = self.center_crop_size

        if self.modality in ("deepbacs", "monusac"):
            requested_img_size = self.cfg.get("img_size")
            requested_mode = None
            if isinstance(requested_img_size, dict):
                requested_mode = str(requested_img_size.get("mode", "")).lower()
            if requested_mode != "native":
                print(
                    f"[SegTrainer] modality={self.modality} forces img_size.mode='native' "
                    "(no resizing in pipeline)."
                )
            self.img_size_cfg = {"mode": "native"}
        else:
            self.img_size_cfg = deepcopy(self.cfg.get("img_size", DEFAULT_IMG_SIZE_CFG))
            if "img_size" not in self.cfg:
                print("[SegTrainer] img_size not set in config; defaulting to longest_edge=1022.")
        self.cfg["img_size"] = deepcopy(self.img_size_cfg)

        # --- seed (repro) ---
        # Hard failure, not a warning: a missing seed used to fall back to 0 silently,
        # which ran every "repeat" of a sweep at the same seed and produced variance
        # that was GPU non-determinism rather than seed variance.
        if not self.cfg.get("seed_explicit", False):
            raise ValueError(
                "No 'seed' set in this config. Every training run must set one explicitly "
                "so that repeats actually differ. Set 'seed: <int>' in the config, "
                "select a benchmark suite with explicit repeats, or pass --set seed=<int> "
                "to scripts.benchmark."
            )
        seed = int(self.cfg["seed"])
        import random, numpy as np
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.seed = seed

        # -------- device & out ----------
        self.device = pick_device(self.cfg.get("device", "auto"))
        print(">> Using device:", self.device)

        task_type = self.cfg.get("task_type", "seg")
        self.out_dir = setup_run_dir(
            self.cfg,
            task_type=task_type,
            subdirs=("logs", "ckpts", "figs", "figs/previews"),
        )
        self.ckpt_dir = self.out_dir / "ckpts"
        self.fig_dir = self.out_dir / "figs"
        self.previews_dir = self.fig_dir / "previews"
        backbone_cfg = resolve_backbone_cfg(self.cfg)
        self.backbone_cfg = backbone_cfg
        preprocess_cfg = resolve_preprocess_cfg(self.cfg, default_img_size=self.img_size_cfg)
        self.preprocess_cfg = preprocess_cfg
        write_run_info(
            self.out_dir,
            {
                "task_type": task_type,
                "modality": self.modality,
                "device": str(self.device),
                "img_size": self.cfg.get("img_size"),
                "backbone_name": backbone_cfg.get("name"),
                "backbone_variant": backbone_cfg.get("variant"),
                "preprocess_preset": preprocess_cfg.get("preset"),
                "data_augmentation": self.data_augmentation,
                "data_augmentation_prob": self.data_augmentation_prob,
                "augmentation_policy": self.aug_policy,
                "clahe_norm": self.clahe_norm,
                "center_crop_size": self.center_crop_size,
            },
        )

        # -------- dataset selection ----------
        dataset_cfg = self.cfg.get("dataset", {})
        dataset_type = str(dataset_cfg.get("type", "lucchi")).lower()
        dataset_params = dict(dataset_cfg.get("params", {}))
        dataset_map = {
            "lucchi": LucchiSegDataset,
            "droso": DrosoSegDataset,
            "paired": PairedDirsSegDataset,
        }
        DatasetClass = dataset_map.get(dataset_type)
        if DatasetClass is None:
            raise ValueError(
                f"Unsupported dataset.type '{dataset_type}'. "
                "Use 'lucchi', 'droso', or 'paired'."
            )
        if dataset_type == "lucchi":
            dataset_params.setdefault("recursive", False)
            dataset_params.setdefault("zfill_width", 4)
            dataset_params.setdefault("image_prefix", "mask")
        elif dataset_type == "droso":
            dataset_params.setdefault("recursive", True)
        if self.modality in ("deepbacs", "monusac"):
            dataset_params["center_crop_size"] = self.center_crop_size
        dataset_params = _filter_dataset_params(DatasetClass, dataset_params, dataset_type)

        def _build_dataset(img_dir, mask_dir, transform):
            kwargs = {
                "img_size": self.img_size_cfg,
                "to_rgb": True,
                "transform": transform,
                "binarize": bool(self.cfg.get("binarize", True)),
                "binarize_threshold": int(self.cfg.get("binarize_threshold", 128)),
            }
            kwargs.update(dataset_params)
            return DatasetClass(
                img_dir,
                mask_dir,
                **kwargs,
            )

        t_train = em_seg_transforms(clahe_norm=self.clahe_norm)   # deterministic pipeline (resize handled in dataset)
        t_val   = em_seg_transforms(clahe_norm=self.clahe_norm)

        # -------- base dataset (NO transform) ----------
        base_ds = _build_dataset(
            self.cfg["train_img_dir"],
            self.cfg["train_mask_dir"],
            transform=None,
        )

        # -------- training and validation subsets ----------
        subset_manifest = None
        if self.cfg.get("source_subset"):
            if self.cfg.get("pooled_ablation"):
                raise ValueError("A training run cannot combine source_subset and pooled_ablation")
            train_idx, val_idx, matched_train_samples, subset_manifest = resolve_source_subset(
                self.cfg, base_ds.pairs,
            )
        else:
            train_idx, val_idx = split_indices(
                len(base_ds),
                float(self.cfg.get("val_ratio", 0.1)),
                int(self.cfg.get("split_seed", 42)),
            )
            matched_train_samples = len(train_idx)
            if self.cfg.get("pooled_ablation"):
                train_idx, subset_manifest = select_training_subset(
                    self.cfg, base_ds.pairs, train_idx, val_idx,
                )
        if subset_manifest is not None:
            (self.out_dir / "training_subset.json").write_text(
                json.dumps(subset_manifest, indent=2) + "\n", encoding="utf-8",
            )

        def make_subset_dataset(src_ds, index_list, transform):
            ds = _build_dataset(
                self.cfg["train_img_dir"],
                self.cfg["train_mask_dir"],
                transform=transform,
            )
            ds.pairs = [src_ds.pairs[i] for i in index_list]
            return ds

        # -------- final datasets ----------
        self.train_ds = make_subset_dataset(base_ds, train_idx, t_train)
        self.val_ds   = make_subset_dataset(base_ds, val_idx,   t_val)   # no train aug on validation
        self.expected_group_count = infer_expected_group_count(self.cfg)
        val_names = [str(img_path.stem) for img_path, _ in self.val_ds.pairs]
        self.val_preview_indices = []
        if val_names and self.expected_group_count in (2, 3):
            val_grouping = infer_sample_grouping(
                val_names,
                expected_groups=self.expected_group_count,
            )
            self.val_preview_indices = select_balanced_preview_indices(
                val_grouping,
                seed=self.seed,
                expected_groups=self.expected_group_count,
            )
        if not self.val_preview_indices:
            self.val_preview_indices = list(range(min(4, len(self.val_ds))))

        # -------- loaders ----------
        pin = (self.device.type == "cuda")
        sampler = None
        if subset_manifest is not None:
            # A RandomSampler without replacement concatenates shuffled passes
            # when num_samples exceeds the subset size. Keeping the original
            # number of draws also preserves the last batch size.
            sampler = RandomSampler(self.train_ds, replacement=False, num_samples=matched_train_samples)
        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=self.cfg["batch_size"],
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=self.cfg["num_workers"],
            pin_memory=pin,
            collate_fn=self._pad_collate,
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_size=self.cfg["batch_size"],
            shuffle=False,
            num_workers=self.cfg["num_workers"],
            pin_memory=pin,
            collate_fn=self._pad_collate,
        )

        # -------- model ----------
        self.backbone = build_backbone(self.backbone_cfg, device=self.device)
        # Convolutional backbones expose multi-scale skips and need a UNet decoder;
        # ViT backbones emit a single patch-token grid consumed by SegHeadDeconv.
        self.use_unet = str(self.backbone_cfg.get("name", "")).lower() == "resnet50"
        if self.use_unet:
            self.head = UNetDecoder(
                encoder_channels=(64, 256, 512, 1024, 2048),
                num_classes=self.cfg["num_classes"],
            ).to(self.device)
        else:
            self.head = SegHeadDeconv(
                in_ch=self.backbone.embed_dim,
                num_classes=self.cfg["num_classes"],
                n_ups=4,
                base_ch=512,
            ).to(self.device)

        self.full_finetune = resolve_full_finetune(self.cfg)
        # -------- LoRA ----------
        self.lora_names = []
        audit = apply_peft(
            self.backbone.model,
            self.cfg,
            run_dir=self.out_dir,
            backbone_info=self.backbone_cfg,
        )
        self.lora_enabled = audit is not None
        if audit is not None:
            self.lora_names = audit.targets
        self.backbone.to(self.device)  # ensure LoRA modules on device
        for p in self.head.parameters():
            p.requires_grad = True

        # -------- full fine-tune ----------
        if self.full_finetune:
            for p in self.backbone.model.parameters():
                p.requires_grad = True

        # -------- optim / loss ----------
        if self.full_finetune:
            params = list(self.backbone.model.parameters()) + list(self.head.parameters())
        elif self.lora_enabled:
            params = list(self.head.parameters()) + list(lora_parameters(self.backbone.model))
        else:
            params = list(self.head.parameters())
        self.trainable_params = params
        self.optimizer = torch.optim.AdamW(params, lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        self.n_params_encoder = sum(p.numel() for p in self.backbone.model.parameters())
        self.n_params_decoder = sum(p.numel() for p in self.head.parameters())
        self.n_params_trainable = sum(p.numel() for p in self.trainable_params)
        print(
            f"[params] encoder={self.n_params_encoder:,} decoder={self.n_params_decoder:,} "
            f"total={self.n_params_encoder + self.n_params_decoder:,} "
            f"trainable={self.n_params_trainable:,}"
        )
        if not self.full_finetune:
            print(
                "[warn] unexpected trainable in backbone:",
                [n for n, p in self.backbone.model.named_parameters() if p.requires_grad and "lora_" not in n][:15],
            )
        self.criterion = build_criterion(self.cfg, device=self.device)
        self.epochs = int(self.cfg["epochs"])
        self.patience = max(1, int(self.cfg.get("patience", 20)))
        self.clip_grad_norm = float(self.cfg.get("clip_grad_norm", 0.0))

        # -------- AMP ----------
        self.use_amp = bool(self.cfg.get("amp", True))
        if self.device.type == "cuda":
            from torch.amp import GradScaler, autocast
            self.scaler = GradScaler("cuda", enabled=self.use_amp)
            self.autocast = lambda: autocast("cuda", enabled=self.use_amp)
        elif self.device.type == "mps":
            from torch import autocast
            self.scaler = None
            self.autocast = lambda: autocast(device_type="mps", enabled=self.use_amp)
        else:
            from torch import autocast
            self.scaler = None
            self.autocast = lambda: autocast(device_type="cpu", enabled=False)

        # -------- save config & lora list ----------
        with open(self.out_dir / "lora_layers.txt", "w") as f:
            for n in self.lora_names:
                f.write(n + "\n")

    @staticmethod
    def _pad_collate(batch):
        imgs, masks, names = zip(*batch)
        max_h = max(img.shape[-2] for img in imgs)
        max_w = max(img.shape[-1] for img in imgs)
        padded_imgs = []
        padded_masks = []
        for img, mask in zip(imgs, masks):
            c = img.shape[0]
            h, w = img.shape[-2], img.shape[-1]
            pad_img = img.new_zeros((c, max_h, max_w))
            pad_img[:, :h, :w] = img
            padded_imgs.append(pad_img)

            mh, mw = mask.shape[-2], mask.shape[-1]
            pad_mask = mask.new_full((max_h, max_w), 0)
            pad_mask[:mh, :mw] = mask
            padded_masks.append(pad_mask)
        imgs_tensor = torch.stack(padded_imgs)
        masks_tensor = torch.stack(padded_masks)
        return imgs_tensor, masks_tensor, list(names)

    def _forward_logits(self, imgs, out_hw, backbone_grad: bool = True):
        """Backbone -> decoder, dispatching on the backbone's feature layout."""
        if backbone_grad:
            out = self.backbone(imgs)
        else:
            with torch.no_grad():
                out = self.backbone(imgs)
        if self.use_unet:
            return self.head(out.feature_maps, out_hw=out_hw)
        return self.head(patch_tokens_to_grid(out), out_hw=out_hw)

    def train(self):
        best_val = float('inf')
        best_epoch = 0
        val_loss = float('inf')
        avg_train = float('inf')
        augmented_images_total = 0
        augmented_images_last_epoch = 0
        best_path = self.ckpt_dir / "best_model.pt"
        last_path = self.ckpt_dir / "last_model.pt"

        img_tag = self.cfg.get("img_size")
        if isinstance(img_tag, (list, tuple)) and img_tag:
            img_tag_str = f"{img_tag[0]}x{img_tag[1]}" if len(img_tag) > 1 else str(img_tag[0])
        elif isinstance(img_tag, dict):
            tgt = img_tag.get("target") or img_tag.get("target_long_edge")
            mode = img_tag.get("mode", "var")
            img_tag_str = f"{mode}-{tgt}" if tgt else mode
        else:
            img_tag_str = str(img_tag)
        backbone_tag = f"{self.backbone_cfg.get('name')}-{self.backbone_cfg.get('variant')}"
        run_name = (
            f"{backbone_tag}_img{img_tag_str}_"
            f"{'fullft' if self.full_finetune else ('lora' if getattr(self, 'lora_enabled', False) else 'head')}"
        )
        print(f"[train] run_name={run_name}")

        # --------- training loop ----------
        # Wall time per epoch and peak GPU memory, recorded so a short pilot run can
        # answer "does the full sweep fit, and how long will it take" from data rather
        # than from an estimate. Costs nothing: two counters and a reset.
        import time as _time
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train_started = _time.perf_counter()
        epoch_seconds = []
        epochs_since_improve = 0
        epochs_completed = 0
        optimizer_updates = 0
        best_optimizer_updates = 0
        updates_per_epoch = len(self.train_loader)
        best_train_loss = float("inf")
        last_train_loss = float("inf")
        last_val_loss = float("inf")
        epoch_history = [] if self.cfg.get("wandb", False) else None
        for epoch in range(1, self.epochs + 1):
            epoch_started = _time.perf_counter()
            self.backbone.train(self.full_finetune or self.lora_enabled)
            self.head.train(True)

            running = 0.0
            augmented_images_epoch = 0
            # TRAIN
            for imgs, masks, _ in self.train_loader:
                masks = masks.long()
                imgs = imgs.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)
                if self.data_augmentation:
                    imgs, masks, n_aug = em_seg_online_augment(
                        imgs,
                        masks,
                        prob=self.data_augmentation_prob,
                        max_shift_percent=self.aug_shift_percent,
                    )
                    augmented_images_epoch += int(n_aug)

                self.optimizer.zero_grad(set_to_none=True)

                logits = self._forward_logits(
                    imgs,
                    out_hw=masks.shape[-2:],
                    backbone_grad=self.full_finetune or self.lora_enabled,
                )

                loss = self.criterion(logits, masks.unsqueeze(1)) # From (B, H, W) to (B, K, H, W)  as expected by Monai DiceLoss
                
                # backward
                loss.backward()
                if self.clip_grad_norm and self.clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=self.clip_grad_norm)
                self.optimizer.step()
                optimizer_updates += 1
                running += loss.item()
            avg_train = running / max(1, updates_per_epoch)
            augmented_images_last_epoch = augmented_images_epoch
            augmented_images_total += augmented_images_epoch

            # VAL
            self.backbone.eval()
            self.head.eval()
            val_loss = 0.0
            fg_gt_total = fg_pred_total = 0
            bg_gt_total = bg_pred_total = 0

            with torch.no_grad():
                preview_samples = []
                preview_order = {
                    idx: rank for rank, idx in enumerate(self.val_preview_indices)
                }
                preview_index_set = set(self.val_preview_indices)
                val_global_idx = 0
                for i, (imags, masks, names) in enumerate(self.val_loader):
                    masks = masks.long()
                    imgs = imags.to(self.device, non_blocking=True)
                    masks = masks.to(self.device, non_blocking=True)

                    logits = self._forward_logits(imgs, out_hw=masks.shape[-2:])
                    loss = self.criterion(logits, masks.unsqueeze(1)) # From (B, H, W) to (B, K, H, W)  as expected by Monai DiceLoss
                    val_loss += float(loss)

                    pred = logits.argmax(1)
                    fg_gt_total  += (masks == 1).sum().item()
                    fg_pred_total+= (pred  == 1).sum().item()
                    bg_gt_total  += (masks == 0).sum().item()
                    bg_pred_total+= (pred  == 0).sum().item()

                    if preview_index_set:
                        preds_cpu = logits.detach().argmax(1).cpu()
                        gts_cpu = masks.detach().cpu()
                        imgs_vis = denorm_imagenet(imags.detach().cpu()).clamp(0, 1)

                        H, W = gts_cpu.shape[-2:]
                        if imgs_vis.shape[-2:] != (H, W):
                            imgs_vis = F.interpolate(
                                imgs_vis, size=(H, W), mode="bilinear", align_corners=False
                            )

                        pred_rgb = colorize_mask(preds_cpu, self.cfg["num_classes"])
                        gt_rgb = colorize_mask(gts_cpu, self.cfg["num_classes"])

                        for j in range(imgs.size(0)):
                            sample_idx = val_global_idx + j
                            if sample_idx not in preview_index_set:
                                continue
                            preview_samples.append(
                                {
                                    "image": imgs_vis[j],
                                    "gt": gt_rgb[j],
                                    "pred": pred_rgb[j],
                                    "name": str(names[j]),
                                    "_preview_rank": preview_order.get(sample_idx, len(preview_samples)),
                                }
                            )
                    val_global_idx += imgs.size(0)

                if preview_samples:
                    grid_dir = self.previews_dir
                    grid_dir.mkdir(parents=True, exist_ok=True)
                    preview_samples = sorted(
                        preview_samples,
                        key=lambda sample: int(sample.get("_preview_rank", 10**9)),
                    )
                    for sample in preview_samples:
                        sample.pop("_preview_rank", None)
                    save_triptych_grid(
                        preview_samples,
                        out_path=str(grid_dir / f"ep{epoch:03d}_triptych.png"),
                        title=f"Epoch {epoch} — Validation Triptychs"
                    )

            val_loss /= max(1, len(self.val_loader))
            last_train_loss = float(avg_train)
            last_val_loss = float(val_loss)
            if epoch_history is not None:
                epoch_history.append({
                    "epoch": epoch,
                    "train_loss": last_train_loss,
                    "val_loss": last_val_loss,
                })
            epochs_completed = epoch
            epoch_seconds.append(_time.perf_counter() - epoch_started)
            peak_note = ""
            if self.device.type == "cuda":
                peak_note = f"  peak_gpu={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB"
            print(
                f"[epoch {epoch}/{self.epochs}] train_loss={avg_train:.4f}  "
                f"val_loss={val_loss:.4f}  {epoch_seconds[-1]:.1f}s{peak_note}"
            )
            if self.data_augmentation:
                print(
                    f"[epoch {epoch}/{self.epochs}] augmented_images={augmented_images_epoch} "
                    f"(online, p={self.data_augmentation_prob:.2f}, shift={self.aug_shift_percent:.2%})"
                )

            # Checkpoints
            ckpt = {
                "head": self.head.state_dict(),
                "backbone_lora": {k: v for k, v in self.backbone.model.state_dict().items() if "lora_" in k},
                "cfg": self.cfg,
                "epoch": int(epoch),
                "optimizer_updates": optimizer_updates,
                "val_loss": float(val_loss),
            }
            if self.full_finetune:
                ckpt["backbone"] = self.backbone.model.state_dict()

            torch.save(ckpt, last_path)
            print(f"[ckpt] wrote {last_path.name}")

            if val_loss < best_val:
                best_val = float(val_loss)
                best_epoch = epoch
                best_optimizer_updates = optimizer_updates
                best_train_loss = float(avg_train)
                epochs_since_improve = 0
                torch.save(ckpt, best_path)
                print(f"[ckpt] NEW BEST -> {best_path.name} (val_loss={best_val:.4f})")
            else:
                epochs_since_improve += 1

            if epochs_since_improve >= self.patience:
                print(f"[early_stop] no val improvement for {self.patience} epochs — stopping at epoch {epoch}")
                break
        update_metrics(
            self.out_dir,
            "train",
            {
                "best_val_loss": float(best_val),
                "best_epoch": int(best_epoch),
                "best_train_loss": float(best_train_loss),
                "last_val_loss": float(last_val_loss),
                "last_train_loss": float(last_train_loss),
                "last_epoch": int(epochs_completed),
                "max_epochs": int(self.epochs),
                "patience": int(self.patience),
                "optimizer_updates": optimizer_updates,
                "best_optimizer_updates": best_optimizer_updates,
                "updates_per_epoch": updates_per_epoch,
                "seed": int(self.seed),
                "modality": self.modality,
                "data_augmentation": self.data_augmentation,
                "data_augmentation_prob": self.data_augmentation_prob,
                "augmentation_policy": self.aug_policy,
                "augmented_images_last_epoch": int(augmented_images_last_epoch),
                "augmented_images_total": int(augmented_images_total),
                "clahe_norm": self.clahe_norm,
                "center_crop_size": int(self.center_crop_size),
                "params_encoder": int(self.n_params_encoder),
                "params_decoder": int(self.n_params_decoder),
                "params_total": int(self.n_params_encoder + self.n_params_decoder),
                "params_trainable": int(self.n_params_trainable),
                "train_seconds_total": float(_time.perf_counter() - train_started),
                "train_seconds_per_epoch": (
                    float(sum(epoch_seconds) / len(epoch_seconds)) if epoch_seconds else None
                ),
                "peak_gpu_mem_gib": (
                    float(torch.cuda.max_memory_allocated() / 2**30)
                    if self.device.type == "cuda" else None
                ),
                **({"epoch_history": epoch_history} if epoch_history is not None else {}),
            },
        )
