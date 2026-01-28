#!/bin/bash
#SBATCH --job-name=exforl_ultimate
#SBATCH --output=slurm/logs/exforl_ultimate_output.log
#SBATCH --error=slurm/logs/exforl_ultimate_error.log

#SBATCH --nodes=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:7g.79gb:1
#SBATCH --mem=100G
#SBATCH --time=96:00:00
#SBATCH --partition=ultimate
#SBATCH --qos=ultimate
#SBATCH --account=ultimate

# Run the Python script
srun hostname

# print MIG devices ids for debugging
echo $CUDA_VISIBLE_DEVICES

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate prediction

python exforl/train.py --env_id Hopper-v5 --seeds 42
