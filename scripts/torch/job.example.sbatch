#!/bin/bash
# Single-job template: copy next to your checkout (e.g. my_run.sbatch), edit
# the #SBATCH header and the command, then `sbatch my_run.sbatch` from the
# repo root. See docs/cluster.md.
#SBATCH --account=<account>
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --job-name=my_run
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G

[ -f env.sh ] && source env.sh   # SIF, DATASET_DIR, ... (scripts/torch/env.example.sh)

exec bash scripts/torch/container_run.sbatch \
    .venv/bin/python projects/adajepa/train.py --config-name=pushobj_gem
