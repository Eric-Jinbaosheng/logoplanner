# LoGoPlanner — LaCT (Locally Attentive Cross-Temporal) Decoder — replaces standard Transformer decoders in the geometry model's camera and point branches with LaCT decoders for improved cross-temporal attention.

Reproduction and extension of [LoGoPlanner](https://github.com/InternRobotics/NavDP) (Localization Grounded Navigation Policy with Metric-aware Visual Geometry).

## Branch: `lact`

LaCT (Locally Attentive Cross-Temporal) Decoder — replaces standard Transformer decoders in the geometry model's camera and point branches with LaCT decoders for improved cross-temporal attention.

## Project Structure

```
baselines/logoplanner/
├── policy_network.py          # LoGoPlanner policy (diffusion + critic)
├── geometry_model.py          # 3D geometry backbone (state encoder)
├── policy_agent.py            # Inference agent (trajectory sampling + selection)
├── policy_backbone.py         # RGBD encoder, token compressor
├── lact_decoder.py            # LaCT (Locally Attentive Cross-Temporal) decoder
├── checkpoint_utils.py        # Checkpoint loading with key prefix stripping
├── logoplanner_server.py      # Flask server for sim evaluation
│
├── train_logoplanner_stage1.py  # Stage 1: geometry backbone training
├── train_logoplanner_stage2.py  # Stage 2: diffusion policy + critic training
│
├── dataset_interndata_n1.py     # InternData-N1 tar dataset
├── dataset_npz_softfilter.py    # NPZ cached dataset with soft height filter
│
├── Pi3/                         # Pi3 visual geometry backbone (submodule)
└── depth_anything/              # Depth Anything V2 (submodule)

sbatch/                          # SLURM job scripts
├── run_logoplanner_stage1_*.sbatch
├── run_logoplanner_stage2_*.sbatch
├── run_logoplanner_recon_eval_stage1.sbatch
├── run_navdp_official_pointgoal_eval.sbatch
└── ...

scripts/                         # Data processing & evaluation utilities
├── precache_softfilter_npz.py   # Pre-cache NPZ episodes with soft height filter
├── eval_reconstruction_stage1.py # Stage 1 reconstruction quality evaluation
├── add_value_labels_to_npz.py   # Generate critic value labels from trajectories
└── ...
```

## Training Pipeline

### Stage 1: Geometry Backbone
Fine-tunes the visual-geometry backbone (Pi3) to predict:
- **Camera poses** (5D: x, y, z, sin_yaw, cos_yaw)
- **Local 3D points** (camera frame)
- **World 3D points** (global frame)

```bash
sbatch sbatch/run_logoplanner_stage1_npz_softfilter.sbatch
```

### Stage 2: Diffusion Policy + Critic
Trains the diffusion-based trajectory generator and critic head.
State encoder and RGBD encoder are frozen from Stage 1.

```bash
# Without critic
sbatch sbatch/run_logoplanner_stage2_npz_softfilter_lact.sbatch

# With critic (requires value labels)
python scripts/add_value_labels_to_npz.py --tar-dir <TAR_DIR> --npz-dir <NPZ_DIR>
sbatch sbatch/run_logoplanner_stage2_npz_softfilter_lact_critic.sbatch
```

### Evaluation

**Reconstruction quality (Stage 1):**
```bash
sbatch sbatch/run_logoplanner_recon_eval_stage1.sbatch
```

**Pointgoal navigation (Stage 2):**
```bash
CHECKPOINT=/path/to/stage2.pt NUM_EPISODES=100 sbatch sbatch/run_navdp_official_pointgoal_eval.sbatch
```

## Key Differences from Official LoGoPlanner

1. **Diffusion decoder depth**: `temporal_depth=16` (matched to official checkpoint)
2. **Soft height filter**: Training data filtered by camera height/pitch with soft weighting
3. **Critic training**: Value labels generated from trajectory distance-to-goal
4. **Trajectory selection**: Progress-based heuristic when critic is unavailable

## Dataset

Uses [InternData-N1](https://huggingface.co/datasets/InternRobotics/InternData-N1) with soft filtering for target camera height (0.8m).

## References

- [LoGoPlanner paper](https://arxiv.org/abs/2512.19629)
- [NavDP benchmark](https://github.com/InternRobotics/NavDP)
- [Pi3 visual geometry](https://github.com/yyfz/Pi3)
