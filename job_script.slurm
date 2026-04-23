#!/bin/sh
#SBATCH --job-name=mask_rcnn_val_inference
#SBATCH --mail-type=ALL
#SBATCH --mail-user="bajaj.32@buckeyemail.osu.edu"
#SBATCH --time=44:01:59
#SBATCH --account=PAS2030
#SBATCH --mem=100gb
#SBATCH --output=mask_rcnn_val_inference.out.%j
#SBATCH --gpus-per-node=1

module load python
module load cuda/9.0.176
source activate ns-vqa

cd /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn

bash val_extract_objects.sh
