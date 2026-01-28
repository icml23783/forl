#!/bin/bash
#SBATCH --job-name=forl_debugging
#SBATCH --output=slurm/logs/forl_debugging_output.log
#SBATCH --error=slurm/logs/forl_debugging_error.log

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

python forl/train.py --env_id Hopper-v5 --seeds 42 --forecast_horizon 2 --forecasting_penalty -0.01
