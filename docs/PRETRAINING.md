# Initialization and post-training

The runnable branch uses independently initialized visual/ICL components followed by
joint prior-data training. Native `--init-from` supports subsequent task-domain
post-training with an identical architecture; `--resume` restores the entire run.
These two operations are deliberately different.

This does not complete the earlier proposal of reusing a specific official TabPFN
checkpoint. Source-level inspection of TabPFN-3.5 at commit
`9d9d8725168810e5f9de76bc68e0d4d6688ae26f` identifies a 1024-wide ICL core, 24 layers,
16 heads and FFN 2048. Our full core is 256-wide, 6 layers, 8 heads and FFN 1024.
Q/K normalization and attention topology also differ. Tensor interpolation, truncating
weights or changing a filename would not establish compatibility.

Candidate upstream checkpoint: `tabpfn-v3.5-20260909.safetensors`. A future genuine
transfer experiment must instantiate compatible internal ICL blocks, provide external
256→1024→256 adapters, explicitly integrate the hypothesis bias, record which layers
were inherited, and compare frozen/fine-tuned/from-scratch conditions. Such an adapter
is a distinct architecture and computational budget. This repository intentionally
fails strict native initialization on incompatible configurations.

The researcher did not download the checkpoint or inspect its safetensors header.
Key/shape observations are source-derived, not tensor-level loading evidence.
No pretrained transfer benefit has been measured. No external weights were copied.

Sources: [official architecture](https://github.com/PriorLabs/TabPFN/blob/9d9d8725168810e5f9de76bc68e0d4d6688ae26f/src/tabpfn/architectures/tabpfn_v3_5.py),
[model card](https://huggingface.co/Prior-Labs/tabpfn_3_5),
[weight license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE).
The inspected weight license has use/distribution restrictions, including derived
models; it must be reviewed before any transfer checkpoint is shared.

## Pretrained vision backbone (2026-11-08)

`model.vision_backbone: dinov2_vits14` turns the visual encoder into the official DINOv2
ViT-S/14 (facebookresearch/dinov2, weights and code Apache-2.0). `train.vision_weights`
points to `dinov2_vits14_pretrain.pth` (sha256 `b938bf1b...0cd9`, stored on the workstation
under `/home/yxy/data/models/dinov2/` with `SOURCE.txt`; not in Git). The loader
(`src/rch_pfn/pretrained.py`) folds LayerScale into the output projections, uses the class
token as the extra always-valid token, resizes positions with the official rule and applies
ImageNet pixel normalization. `tests/test_pretrained.py` compares patch tokens with the
official implementation at commit `7764ea0`: max abs difference 6e-5 on tokens of mean
magnitude 1.9 (float32). `vision_freeze: true` keeps the backbone fixed (13.1M of 34.7M
parameters trainable with the recorder path). The appearance teacher starts from the same
pretrained encoder. No downstream benefit has been measured yet.

The ICL core remains independently initialized: TabPFN-3.5 is incompatible (see above).
