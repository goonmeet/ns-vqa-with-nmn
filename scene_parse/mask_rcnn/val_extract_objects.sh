python tools/test_net.py \
    --dataset clevr_original_val \
    --cfg configs/baselines/e2e_mask_rcnn_R-50-FPN_1x.yaml \
    --load_ckpt ../../pretrained/object_detector.pt \
    --output_dir /fs/scratch/PAS0166/CLEVR_DATA/ns-vqa/mask_rcnn/results/clevr_val_pretrained
