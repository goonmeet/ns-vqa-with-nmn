import cv2
import sys
import pdb
sys.path.append("../lib")
sys.path.append("./lib")
#sys.path.append("../modeling")
print(sys.path)
import time
import torch
import datetime
import nn as mynn
import numpy as np
import utils.logging
from utils.timer import Timer
import utils.net as net_utils
from modeling import model_builder
from collections import defaultdict
from core.test import im_detect_all
from core.config import cfg, cfg_from_file, assert_and_infer_cfg
from core.test_engine import get_roidb_and_dataset, get_eval_functions, empty_results

clevr_comp_cat = 1
dataset = "clevr_original_val"
load_ckpt = "../../pretrained/object_detector.pt"

cfg_from_file("./configs/baselines/e2e_mask_rcnn_R-50-FPN_1x.yaml")

if clevr_comp_cat:
    cfg.MODEL.NUM_CLASSES = 49
    cfg.CLEVR.COMP_CAT = True
else:
    cfg.MODEL.NUM_CLASSES = 4
    cfg.CLEVR.COMP_CAT = False

if 'train' in dataset:
    cfg.TEST.DATASETS = ('clevr_original_train',)
elif 'val' in dataset:
    cfg.TEST.DATASETS = ('clevr_original_val',)
else:
    cfg.TEST.DATASETS = ('clevr_mini',)

assert_and_infer_cfg()

model = model_builder.Generalized_RCNN()
model.eval()

if torch.cuda.is_available():
    model.cuda()

ind_range = None
checkpoint = None
proposal_file = None

if load_ckpt:
    load_name = load_ckpt
    print("loading checkpoint %s", load_name)
    checkpoint = torch.load(load_name, map_location=lambda storage, loc: storage)
    net_utils.load_ckpt(model, checkpoint['model'])
model = mynn.DataParallel(model, cpu_keywords=['im_info', 'roidb'], minibatch=True)

print("loading dataset")
roidb, dataset, start_ind, end_ind, total_num_images = get_roidb_and_dataset(
    dataset, proposal_file, ind_range
)
num_images = len(roidb)
num_classes = cfg.MODEL.NUM_CLASSES
all_boxes, all_segms, all_keyps = empty_results(num_classes, num_images)
timers = defaultdict(Timer)

def extend_results(index, all_res, im_res):
    """Add results for an image to the set of all results at the specified
    index.
    """
    # Skip cls_idx 0 (__background__)
    for cls_idx in range(1, len(im_res)):
        all_res[cls_idx][index] = im_res[cls_idx]

if __name__ == '__main__':
    logger = utils.logging.setup_logging(__name__)
    for i, entry in enumerate(roidb):
        if cfg.TEST.PRECOMPUTED_PROPOSALS:
            # The roidb may contain ground-truth rois (for example, if the roidb
            # comes from the training or val split). We only want to evaluate
            # detection on the *non*-ground-truth rois. We select only the rois
            # that have the gt_classes field set to 0, which means there's no
            # ground truth.
            box_proposals = entry['boxes'][entry['gt_classes'] == 0]
            if len(box_proposals) == 0:
                continue
        else:
            # Faster R-CNN type models generate proposals on-the-fly with an
            # in-network RPN; 1-stage models don't require proposals.
            box_proposals = None

        im = cv2.imread(entry['image'])

        cls_boxes_i, cls_segms_i, cls_keyps_i = im_detect_all(model, im, box_proposals, timers)

        extend_results(i, all_boxes, cls_boxes_i)
        if cls_segms_i is not None:
            extend_results(i, all_segms, cls_segms_i)
        if cls_keyps_i is not None:
            extend_results(i, all_keyps, cls_keyps_i)


        if i % 10 == 0:  # Reduce log file size
            ave_total_time = np.sum([t.average_time for t in timers.values()])
            eta_seconds = ave_total_time * (num_images - i - 1)
            pdb.set_trace()
            eta = str(datetime.timedelta(seconds=int(eta_seconds)))
            det_time = (
                timers['im_detect_bbox'].average_time +
                timers['im_detect_mask'].average_time +
                timers['im_detect_keypoints'].average_time
            )
            misc_time = (
                timers['misc_bbox'].average_time +
                timers['misc_mask'].average_time +
                timers['misc_keypoints'].average_time
            )
            logger.info(
                (
                    'im_detect: range [{:d}, {:d}] of {:d}: '
                    '{:d}/{:d} {:.3f}s + {:.3f}s (eta: {})'
                ).format(
                    start_ind + 1, end_ind, total_num_images, start_ind + i + 1,
                    start_ind + num_images, det_time, misc_time, eta
                )
            )

        if cfg.VIS:
            im_name = os.path.splitext(os.path.basename(entry['image']))[0]
            vis_utils.vis_one_image(
                im[:, :, ::-1],
                '{:d}_{:s}'.format(i, im_name),
                os.path.join(output_dir, 'vis'),
                cls_boxes_i,
                segms=cls_segms_i,
                keypoints=cls_keyps_i,
                thresh=cfg.VIS_TH,
                box_alpha=0.8,
                dataset=dataset,
                show_class=True
            )
        pdb.set_trace()
