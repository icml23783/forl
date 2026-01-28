#!/bin/bash
#SBATCH --job-name=forl_job         # Job name
#SBATCH --output=forl_output.log    # Output log file
#SBATCH --error=forl_error.log      # Error log file

#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:7g.79gb:1
#SBATCH --mem=50G
#SBATCH --time=48:00:00
#SBATCH --partition=ultimate
#SBATCH --qos=ultimate
#SBATCH --account=ultimate

# Run the Python script
srun hostname

# print MIG devices ids for debugging
echo $CUDA_VISIBLE_DEVICES

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate prediction


python forl/train.py --env_id LunarLanderContinuous-v3 --forecasting_penalty 1 -0.1 -0.5 -1 -2
