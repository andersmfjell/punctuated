#!/bin/bash
#SBATCH --job-name=ageing_model_compare
#SBATCH --account=ec201
#SBATCH --time=20:00:00
#SBATCH --mem-per-cpu=30G
#SBATCH --partition=accel
#SBATCH --array=0-0
#SBATCH --gpus=1
#SBATCH --output=/fp/projects01/ec201/userdata/ec-edvardsg/memory_maintainers/model_comparison_results/fit_model-%A-%a.out

## Set up job environment:
set -o errexit  # Exit the script on any error
set -o nounset  # Treat any unset variables as an error

module load Python/3.13.5-GCCcore-14.3.0
module load Miniconda3/22.11.1-1

CONDA_ENV=/fp/homes01/u01/ec-edvardsg/.conda/envs/jax_numpyro_env
PYTHON="${CONDA_ENV}/bin/python"

conda activate /fp/homes01/u01/ec-edvardsg/.conda/envs/jax_numpyro_env

# Change this if the Python model-comparison script has another filename.
PYTHON_SCRIPT=/fp/homes01/u01/ec-edvardsg/bayesplayground/experiments/MemoryMaintainers/RevisionBayesModelSelection/compare_models.py

BASE_OUT_DIR=/fp/projects01/ec201/userdata/ec-edvardsg/memory_maintainers/model_comparison_results

# Select dataset with: sbatch --export=ALL,DATASET=HRS fit_model_array.sh
DATASET="${DATASET:-SHARE}"
DATASET_UPPER="$(echo "${DATASET}" | tr '[:lower:]' '[:upper:]')"

case "${DATASET_UPPER}" in
    SHARE)
        DATA_PATH="/fp/projects01/ec201/userdata/ec-edvardsg/memory_maintainers/SHARE_preprocessed/SHARE_processed.csv"
        ;;
    SHARE_BOTTOM_90)
        DATA_PATH="/fp/projects01/ec201/userdata/ec-edvardsg/memory_maintainers/SHARE_preprocessed/SHARE_bottom_90.csv"
        ;;
    HRS)
        DATA_PATH="/fp/projects01/ec201/userdata/ec-edvardsg/memory_maintainers/HRS_preprocessed/HRS_processed.csv"
        ;;
    HRS_BOTTOM_90)
        DATA_PATH="/fp/projects01/ec201/userdata/ec-edvardsg/memory_maintainers/HRS_preprocessed/HRS_bottom_90.csv"
        ;;
    *)
        echo "Unsupported DATASET='${DATASET}'. Use SHARE, HRS, SHARE_bottom_90, or HRS_bottom_90." >&2
        exit 1
        ;;
esac

OUT_DIR="${BASE_OUT_DIR}/${DATASET_UPPER}"

MODEL_NAMES=(
    #"LGCM"
    #"LGCM+SEGP"
    #"LGCM+SEGP+Burst"
    #"LGCM+SEGP+BurstObs"
    #"LGCM+GGP"
    #"LGCM+GGP+Burst"
    #"LGCM+GGP+BurstObs"
    #"LGCM+GGP+BrokenStickObs"
    "LGCM+GGP+BrokenStickObsWide"
)

MODEL_NAME="${MODEL_NAMES[$SLURM_ARRAY_TASK_ID]}"

echo "SLURM job ID: ${SLURM_JOB_ID}"
echo "Array task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Dataset: ${DATASET_UPPER}"
echo "Model: ${MODEL_NAME}"
echo "Host: $(hostname)"
echo "Starting: $(date)"

mkdir -p "${OUT_DIR}"

"${PYTHON}" "${PYTHON_SCRIPT}" \
    --model_name "${MODEL_NAME}" \
    --out_dir "${OUT_DIR}" \
    --data_path "${DATA_PATH}" \
    --dataset "${DATASET_UPPER,,}"

echo "Finished model ${MODEL_NAME}: $(date)"
