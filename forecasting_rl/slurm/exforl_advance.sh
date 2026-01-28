#!/bin/bash
#SBATCH --job-name=exforl_advance
#SBATCH --output=slurm/logs/exforl_advance_output.log
#SBATCH --error=slurm/logs/exforl_advance_error.log

#SBATCH --nodes=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie_3g.39gb:1
#SBATCH --mem=100G
#SBATCH --time=120:00:00
#SBATCH --partition=advance
#SBATCH --qos=advance
#SBATCH --account=advance

# Run the Python script
srun hostname

# print MIG devices ids for debugging
echo $CUDA_VISIBLE_DEVICES

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate prediction

python exforl/train.py --env_id Hopper-v5 --seeds 42
