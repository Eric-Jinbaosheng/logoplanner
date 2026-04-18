# LoGoPlanner — Transformer Baseline

Transformer Baseline — uses standard Transformer decoders (matching the original LoGoPlanner architecture) for all geometry model branches. This serves as the baseline to validate training code correctness against the official checkpoint.

See the `lact` branch for the LaCT decoder improvement.

## Training Pipeline

Same as the `lact` branch. See that branch's README for full documentation.

## Key Difference

`geometry_model.py` uses standard Transformer decoders inherited from Pi3 for camera and point branches, matching the original LoGoPlanner paper architecture.
