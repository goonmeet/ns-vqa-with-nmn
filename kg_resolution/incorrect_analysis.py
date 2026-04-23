import pdb
import json

val_questions_file_path = "/fs/scratch/PAS0166/CLEVR_DATA/CLEVR_v1.0/questions/CLEVR_val_questions.json"
val_questions = json.load(open(val_questions_file_path, "r"))["questions"]

clevr_val_scenes_parsed_pretrained_file_path = "/fs/scratch/PAS0166/CLEVR_DATA/ns-vqa/attr_net/results/clevr_val_scenes_parsed_pretrained.json"
clevr_val_scenes_parsed_pretrained = json.load(open(clevr_val_scenes_parsed_pretrained_file_path, "r"))["scenes"]

val_question_texts_to_qids = {}
val_qids_to_data = {}
val_qids_to_image_ids = {}

image_id_to_clevr_val_scenes = {}
for data in clevr_val_scenes_parsed_pretrained:
    image_id_to_clevr_val_scenes[data["image_index"]] = data

for question in val_questions:
    if question["question"] not in val_question_texts_to_qids:
        val_question_texts_to_qids[question["question"]] = []
    val_question_texts_to_qids[question["question"]].append(question["question_index"])
    if question["question_index"] not in val_qids_to_data:
        val_qids_to_data[question["question_index"]] = question
    if question["question_index"] not in val_qids_to_image_ids:
        val_qids_to_image_ids[question["question_index"]] = question["image_index"]

input_file = "./exp_clevr/eval_outputs/clevr_rl_gt_layout/00050000.val.ns-vqa-incorrect_all_sorted_modules.json"
incorrect_all_sorted_modules = json.load(open(input_file, "r"))

input_file = "./exp_clevr/eval_outputs/clevr_rl_gt_layout/00050000.val.ns-vqa-incorrect.json"
incorrect_predictions_ns_vqa = json.load(open(input_file, "r"))

input_file = "./exp_clevr/eval_outputs/clevr_rl_gt_layout/00050000.val.ns-vqa-incorrect_qids_to_expr_list.json"
incorrect_qids_to_expr_list = json.load(open(input_file, "r"))

input_file = "./exp_clevr/eval_outputs/clevr_rl_gt_layout/00050000.val.ns-vqa-incorrect_qids_to_sorted_modules.json"
incorrect_qids_to_sorted_modules = json.load(open(input_file, "r"))

for pred_answer, gt_answer, qid in zip(incorrect_predictions_ns_vqa["pred_answers"], \
                                       incorrect_predictions_ns_vqa["gt_answers"],
                                       incorrect_predictions_ns_vqa["all_qids"]):
    if pred_answer != gt_answer:
        print(qid, gt_answer, pred_answer)
        question_data = val_qids_to_data[qid]
        print(question_data["question"])
        print(question_data["answer"])
        print(question_data["program"])
        for layout in incorrect_qids_to_sorted_modules[str(qid)]:
            print(layout)
        #print(incorrect_qids_to_expr_list[str(qid)])
        image_data = image_id_to_clevr_val_scenes[question_data["image_index"]]
        for obj in image_data["objects"]:
            print(obj["size"], obj["shape"], obj["material"], obj["color"])
