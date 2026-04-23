cd /users/PAS1197/osu10691/ns-vqa-zero-shot/scene_parse/mask_rcnn
export PYTHONPATH=$PYTHONPATH:`pwd`
# python tools/test_net.py \
#     --dataset clevr_single_test \
#     --cfg configs/baselines/e2e_mask_rcnn_R-50-FPN_1x.yaml \
#     --load_ckpt /users/PAS1197/osu10691/ns-vqa/pretrained/object_detector.pt \
#     --output_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model

#### Example #1 ####

#### Get the object detections ####
python tools/check_model.py \
    --dataset clevr_original_val \
    --cfg configs/baselines/e2e_mask_rcnn_R-50-FPN_1x.yaml \
    --load_ckpt /users/PAS1197/osu10691/ns-vqa/pretrained/object_detector.pt \
    --output_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model \
    --proposal_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/detections.pkl \
    --image_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/masked_image.png
    # --VIS
    # --image_path /fs/scratch/PAS0166/CLEVR_DATA/raw/CLEVR_v1.0/images/val/CLEVR_val_000000.png \
# /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn

cd /users/PAS1197/osu10691/ns-vqa-zero-shot/scene_parse/attr_net
#### Process the detections ####
python tools/process_proposals.py \
    --dataset clevr \
    --proposal_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/detections.pkl \
    --output_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/clevr_kg_detection_pretrained_0.7.json \
    --score_thresh 0.7

#### Get the attribute detections ####
python tools/run_test.py \
    --run_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model \
    --dataset clevr \
    --load_checkpoint_path /users/PAS1197/osu10691/ns-vqa/pretrained/attribute_net.pt \
    --clevr_val_ann_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/clevr_kg_detection_pretrained_0.7.json \
    --output_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/clevr_kg_detection_scenes_parsed_pretrained.json \
    --clevr_val_img_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/ \
    --num_workers 0

#### Example #2 ####
python tools/check_model.py \
    --dataset clevr_original_val \
    --cfg configs/baselines/e2e_mask_rcnn_R-50-FPN_1x.yaml \
    --load_ckpt /users/PAS1197/osu10691/ns-vqa/pretrained/object_detector.pt \
    --output_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model \
    --proposal_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/detections_101.pkl \
    --image_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/CLEVR_val_000101_masked_known_objs.png

python tools/process_proposals.py \
    --dataset clevr \
    --proposal_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/detections_101.pkl \
    --output_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/clevr_kg_detection_101_pretrained_0.7.json \
    --score_thresh 0.7

python tools/run_test.py \
    --run_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model \
    --dataset clevr \
    --load_checkpoint_path /users/PAS1197/osu10691/ns-vqa/pretrained/attribute_net.pt \
    --clevr_val_ann_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/clevr_kg_detection_101_pretrained_0.7.json \
    --output_path /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/clevr_kg_detection_101_scenes_parsed_pretrained.json \
    --clevr_val_img_dir /users/PAS1197/osu10691/ns-vqa/scene_parse/mask_rcnn/check_model/ \
    --num_workers 0
