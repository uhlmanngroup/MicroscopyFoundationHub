#!/usr/bin/env python3
"""Run only the training stage of a microscopy segmentation benchmark."""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cfg",
        "--config",
        dest="cfg",
        required=True,
        help="Path to YAML config.",
    )
    args = ap.parse_args()

    from dino_peft.trainers.seg_trainer import SegTrainer

    trainer = SegTrainer(args.cfg)
    trainer.train()

if __name__ == "__main__":
    main()
