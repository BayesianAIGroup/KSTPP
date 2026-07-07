#!/bin/bash

#SBATCH --mem=32g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1    # <- match to OMP_NUM_THREADS
#SBATCH --partition=gpuH200x8      # <- or one of: gpuA100x4 gpuA40x4 gpuA100x8 gpuMI100x8
#SBATCH --account=bdyj-delta-gpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH --gpus-per-node=1
#SBATCH --job-name=myjobtest
#SBATCH --time=24:00:00      # hh:mm:ss for the job
#SBATCH --constraint="scratch"
#SBATCH -e slurm-%j.err
#SBATCH -o slurm-%j.out
#SBATCH --output=./log_covid/%x_%A_%a.out
#SBATCH --error=./log_covid/%x_%A_%a.err

#SBATCH --array=0-14

module purge;
module load miniforge3-python;
conda activate /scratch/bcsw/zxu8/stpp_env;
cd /scratch/bcsw/zxu8/KronckerSTPP;
python run_stpp.py --index=${SLURM_ARRAY_TASK_ID};

