#!/bin/bash
#SBATCH --job-name=forl_job         # Job name
#SBATCH --output=forl_output.log    # Output log file
#SBATCH --error=forl_error.log      # Error log file

#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie_3g.39gb
#SBATCH --mem=50G
#SBATCH --time=48:00:00
#SBATCH --partition=advance
#SBATCH --qos=advance
#SBATCH --account=advance

# Run the Python script
srun hostname

# print MIG devices ids for debugging
echo $CUDA_VISIBLE_DEVICES

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate prediction


python forl/train.py --env_id tls --seeds 42 --gamma 0.9 0.75 0.5 0.25 0
