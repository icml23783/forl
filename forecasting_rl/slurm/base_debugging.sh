#!/bin/bash
#SBATCH --job-name=base_debugging
#SBATCH --output=slurm/logs/base_debugging_output.log
#SBATCH --error=slurm/logs/base_debugging_error.log

#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --mem=50G
#SBATCH --time=168:00:00
#SBATCH --partition=debugging
#SBATCH --qos=debugging
#SBATCH --account=debugging

# Run the Python script
srun hostname

# print MIG devices ids for debugging
echo $CUDA_VISIBLE_DEVICES

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate prediction

python base/train.py --env_id highway-fast-v0 --seeds 42
