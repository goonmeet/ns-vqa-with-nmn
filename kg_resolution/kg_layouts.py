import os
import sys
import pdb
import json
import copy
import argparse
import numpy as np
import tensorflow as tf

# Start the session BEFORE importing tensorflow_fold
# to avoid taking up all GPU memory
sess = tf.Session(config=tf.ConfigProto(
    gpu_options=tf.GPUOptions(allow_growth=True),
    allow_soft_placement=False, log_device_placement=False))


def get_all_functions(questions, layout_vocab_cleaned):
    all_functions = set()
    for question_data in val_questions:
        for step in question_data["program"]:
            # print(step)
            if step["function"] not in layout_vocab_cleaned:
                all_functions.add(step["function"])
    return all_functions

# all_functions = ['_Scene', '_Find', '_Filter', '_FindSameProperty', '_Transform', \
#     '_And', '_Or', '_Exist', '_Count', '_EqualNum', '_MoreNum', '_LessNum', \
#     '_SameProperty', '_Describe', '<eos>']


sys.path.append("/users/PAS1197/osu10691/n2nmn/")
from models_clevr.nmn3_assembler import Assembler
from models_clevr.nmn3_model import NMN3Model
from util.clevr_train.data_reader import DataReader
from exp_clevr.data.get_ground_truth_layout import function2module as function2module_from_n2nmn

def fix_imdb_file(imdb_file_tst):
    imdb = np.load(imdb_file_tst, allow_pickle=True)
    new_imdb = []
    for x in imdb:
        temp = copy.deepcopy(x)
        temp["image_path"] = temp["image_path"].replace("/home/bajaj.32/", "/users/PAS1197/osu10691/")
        temp["feature_path"] = temp["feature_path"].replace("/home/bajaj.32/", "/users/PAS1197/osu10691/")
        new_imdb.append(temp)
    np.save(imdb_file_tst.replace(".npy", ""), new_imdb)

# fix_imdb_file(imdb_file_tst)
# fix_imdb_file(imdb_file_train)
# fix_imdb_file(imdb_file_val)

def filter_qids_imdb_file(imdb_file_tst, ns_vqa_results, \
    val_question_texts_to_qids, val_qids_to_data, val_qids_to_image_ids):
    imdb = np.load(imdb_file_tst, allow_pickle=True)
    new_imdb = []
    incorrect_predictions = []

    for pred_answer, qid, gt_answer in zip(ns_vqa_results['pred_answers'], \
        ns_vqa_results['all_qids'], ns_vqa_results['gt_answers']):
        if pred_answer != gt_answer:
            incorrect_predictions.append(qid)

    for x in imdb:
        temp = copy.deepcopy(x)
        for qid in val_question_texts_to_qids[temp["question_str"]]:
            image_id = int(x["image_name"].split("_")[-1].replace(".png", ""))
            if val_qids_to_image_ids[qid] == image_id and qid in incorrect_predictions:
                temp["image_path"] = temp["image_path"].replace("/home/bajaj.32/", "/users/PAS1197/osu10691/")
                temp["feature_path"] = temp["feature_path"].replace("/home/bajaj.32/", "/users/PAS1197/osu10691/")
                new_imdb.append(temp)
                break
            else:
                continue

    new_file_name = imdb_file_tst.replace(".npy", "_incorrect_ns-vqa.npy")
    np.save(new_file_name, new_imdb)
    return new_file_name

def recursive_print(expr_list, x = []):

    # print("module", expr_list["module"])
    # print("output_type", expr_list["output_type"])
    # print("time_idx", expr_list["time_idx"])
    # print("batch_idx", expr_list["batch_idx"])
    x.insert(0, {"module" : expr_list["module"], \
               "output_type" : expr_list["output_type"], \
               "time_idx" : expr_list["time_idx"], \
               "batch_idx" : expr_list["batch_idx"], \
                })
    # print(x)
    # if "input_0" in expr_list:
    #     print("input_0", expr_list["input_0"], x)
    # if "input_1" in expr_list:
    #     print("input_1", expr_list["input_1"], x)
    if "input_0" in expr_list:
        return recursive_print(expr_list["input_0"], x)
    if "input_1" in expr_list:
        return recursive_print(expr_list["input_1"], x)
    else:
        return x

def run_test(dataset_tst, save_file, eval_output_file):
    if dataset_tst is None:
        return
    print('Running test...')
    answer_correct = 0
    layout_correct = 0
    layout_valid = 0
    num_questions = 0

    answer_word_list = dataset_tst.batch_loader.answer_dict.word_list
    output_answers = []

    # Predictions for File
    all_qids = []
    gt_answers = []
    all_expr_list = []
    all_sorted_modules = []
    qids_to_expr_list = {}
    qids_to_sorted_modules = {}

    for batch in dataset_tst.batches():
        # set up input and output tensors
        h = sess.partial_run_setup(
            [nmn3_model_tst.predicted_tokens, nmn3_model_tst.scores],
            [input_seq_batch, seq_length_batch, image_feat_batch,
             nmn3_model_tst.compiler.loom_input_tensor, expr_validity_batch])

        # Part 0 & 1: Run Convnet and generate module layout
        tokens = sess.partial_run(h, nmn3_model_tst.predicted_tokens,
            feed_dict={input_seq_batch: batch['input_seq_batch'],
                       seq_length_batch: batch['seq_length_batch'],
                       image_feat_batch: batch['image_feat_batch']})

        # compute the accuracy of the predicted layout
        if dataset_tst.batch_loader.load_gt_layout:
            gt_tokens = batch['gt_layout_batch']
            layout_correct += np.sum(
                np.all(np.logical_or(tokens == gt_tokens,
                                     gt_tokens == assembler.EOS_idx),
                       axis=0))

        # Assemble the layout tokens into network structure
        expr_list, expr_validity_array = assembler.assemble(tokens)
        layout_valid += np.sum(expr_validity_array)

        # Build TensorFlow Fold input for NMN
        expr_feed = nmn3_model_tst.compiler.build_feed_dict(expr_list)
        sorted_module_list = [recursive_print(expr_item, []) for expr_item in expr_list]


        # Part 2: Run NMN and learning steps
        scores_val = sess.partial_run(h, nmn3_model_tst.scores, feed_dict=expr_feed)

        # compute accuracy
        predictions = np.argmax(scores_val, axis=1)
        if dataset_tst.batch_loader.load_answer:
            labels = batch['answer_label_batch']
            answer_correct += np.sum(predictions == labels)
        num_questions += len(expr_validity_array)
        batch_predicted_answers = [answer_word_list[p] for p in predictions]
        output_answers.extend(batch_predicted_answers)
        batch_gt_answers = [answer_word_list[l] for l in labels]
        gt_answers.extend(batch_gt_answers)
        all_qids.extend([int(qid) for qid in batch["qids"]])

        # print(expr_list[0])
        # print(sorted_module_list[0])

        for qid_ix in range(0, len(batch["qids"])):
            qid = batch["qids"][qid_ix]
            gt_answer = batch_gt_answers[qid_ix]
            assert val_qids_to_data[qid]["answer"] == gt_answer
            # print(qid)
            qids_to_expr_list[int(qid)] = expr_list[qid_ix]
            qids_to_sorted_modules[int(qid)] = sorted_module_list[qid_ix]

        all_expr_list.extend(expr_list)
        all_sorted_modules.extend(sorted_module_list)

        expr_feed[expr_validity_batch] = expr_validity_array



    predictions_results = {
        "pred_answers" : output_answers,
        "gt_answers" : gt_answers,
        "all_qids" : all_qids
    }
    print("Len of qids_to_expr_list:", len("qids_to_expr_list"))
    print("Len of qids_to_sorted_modules:", len("qids_to_sorted_modules"))

    answer_accuracy = answer_correct / num_questions
    layout_accuracy = layout_correct / num_questions
    layout_validity = layout_valid / num_questions
    print('On split: %s' % tst_image_set)
    print('\tanswer accuracy = %f (%d / %d)' %
          (answer_accuracy, answer_correct, num_questions))
    print('\tlayout accuracy = %f (%d / %d)' %
          (layout_accuracy, layout_correct, num_questions))
    print('\tlayout validity = %f (%d / %d)' %
          (layout_validity, layout_valid, num_questions))


    all_sorted_modules.sort(key=len)

    # write the results to file
    with open(save_file, 'w') as f:
        print('On split: %s' % tst_image_set, file=f)
        print('\tanswer accuracy = %f (%d / %d)' %
          (answer_accuracy, answer_correct, num_questions), file=f)
        print('\tlayout accuracy = %f (%d / %d)' %
              (layout_accuracy, layout_correct, num_questions), file=f)
        print('\tlayout validity = %f (%d / %d)' %
              (layout_validity, layout_valid, num_questions), file=f)
    with open(eval_output_file, 'w') as f:
        f.writelines([a + '\n' for a in output_answers])
        print('prediction file written to', eval_output_file)
        json.dump(predictions_results, open(eval_output_file.replace(".txt", ".json"), "w"))
        print('prediction metadata file written to', eval_output_file.replace(".txt", ".json"))
        json.dump(all_expr_list, open(eval_output_file.replace(".txt", "_all_expr_list.json"), "w"))
        print('all_expr_list metadata file written to', eval_output_file.replace(".txt", "_all_expr_list.json"))
        json.dump(all_sorted_modules, open(eval_output_file.replace(".txt", "_all_sorted_modules.json"), "w"))
        print('all_sorted_modules metadata file written to', eval_output_file.replace(".txt", "_all_sorted_modules.json"))
        json.dump(qids_to_expr_list, open(eval_output_file.replace(".txt", "_qids_to_expr_list.json"), "w"))
        print('qids_to_expr_list metadata file written to', eval_output_file.replace(".txt", "_qids_to_expr_list.json"))
        json.dump(qids_to_sorted_modules, open(eval_output_file.replace(".txt", "_qids_to_sorted_modules.json"), "w"))
        print('qids_to_sorted_modules metadata file written to', eval_output_file.replace(".txt", "_qids_to_sorted_modules.json"))


    module_lens = {}
    for x in all_sorted_modules:
        if len(x) not in module_lens:
            module_lens[len(x)] = 0
        module_lens[len(x)] += 1

    print(module_lens)

    return all_expr_list, all_sorted_modules, module_lens


def print_programs(qids):
    for qid in qids:
        print(qid)
        o=o

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--exp_name', default="clevr_rl_gt_layout")
    parser.add_argument('--test_split', default="val")
    parser.add_argument('--snapshot_name', default="00050000")
    parser.add_argument('--evaluation_type', default="ns-vqa-incorrect",
                           choices=['ns-vqa-incorrect', 'val_split',])
    args = parser.parse_args()

    exp_name = args.exp_name
    tst_image_set = args.test_split
    snapshot_name = args.snapshot_name
    evaluation_type = args.evaluation_type
    filter_qids_from_imdb_file = False
    if evaluation_type == "ns-vqa-incorrect":
        filter_qids_from_imdb_file = True

    gpu_id = args.gpu_id  # set GPU id to use
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Module parameters
    H_feat = 10
    W_feat = 15
    D_feat = 512
    embed_dim_txt = 300
    embed_dim_nmn = 300
    lstm_dim = 512
    num_layers = 2
    T_encoder = 45
    T_decoder = 20
    N = 64
    prune_filter_module = True

    # Trained model file
    snapshot_file = '/users/PAS1197/osu10691/n2nmn/exp_clevr/tfmodel/%s/%s' % (exp_name, snapshot_name)

    # Data files
    vocab_question_file = '../nmn_dependencies/vocabulary_clevr.txt'
    vocab_layout_file = '../nmn_dependencies/vocabulary_layout.txt'
    vocab_answer_file = '../nmn_dependencies/answers_clevr.txt'

    imdb_file_tst = '/users/PAS1197/osu10691/n2nmn/exp_clevr/data/imdb/imdb_%s.npy' % tst_image_set
    imdb_file_train = '/users/PAS1197/osu10691/n2nmn/exp_clevr/data/imdb/imdb_trn.npy'
    imdb_file_val = '/users/PAS1197/osu10691/n2nmn/exp_clevr/data/imdb/imdb_val.npy'

    val_questions_file_path = "/fs/scratch/PAS0166/CLEVR_DATA/CLEVR_v1.0/questions/CLEVR_val_questions.json"
    layout_vocab_file_path = "/users/PAS1197/osu10691/ns-vqa-with-nmn/nmn_dependencies/vocabulary_layout.txt"
    ns_vqa_results_file = "./result_pretrained_val_predictions_gt_ans_programs.json"

    val_questions = json.load(open(val_questions_file_path, "r"))["questions"]
    layout_vocab = [x.strip() for x in open(layout_vocab_file_path, "r").readlines()]

    layout_vocab_cleaned = [x.replace("_", "").lower() for x in layout_vocab]
    all_functions = get_all_functions(val_questions, layout_vocab_cleaned)

    val_question_texts_to_qids = {}
    val_qids_to_data = {}
    val_qids_to_image_ids = {}
    for question in val_questions:
        if question["question"] not in val_question_texts_to_qids:
            val_question_texts_to_qids[question["question"]] = []
        val_question_texts_to_qids[question["question"]].append(question["question_index"])
        if question["question_index"] not in val_qids_to_data:
            val_qids_to_data[question["question_index"]] = question
        if question["question_index"] not in val_qids_to_image_ids:
            val_qids_to_image_ids[question["question_index"]] = question["image_index"]

    save_file = '/users/PAS1197/osu10691/n2nmn/exp_clevr/results/%s/%s.%s.%s.txt' \
                % (exp_name, snapshot_name, tst_image_set, evaluation_type)
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    eval_output_file = './exp_clevr/eval_outputs/%s/%s.%s.%s.txt'\
                % (exp_name, snapshot_name, tst_image_set, evaluation_type)
    os.makedirs(os.path.dirname(eval_output_file), exist_ok=True)

    assembler = Assembler(vocab_layout_file)

    if filter_qids_from_imdb_file:
        ns_vqa_results = json.load(open(ns_vqa_results_file, "r"))
        imdb_file_tst = filter_qids_imdb_file(imdb_file_tst, ns_vqa_results, \
            val_question_texts_to_qids, val_qids_to_data, val_qids_to_image_ids)

    data_reader_tst = DataReader(imdb_file_tst, shuffle=False, one_pass=True,
                                 batch_size=N,
                                 T_encoder=T_encoder,
                                 T_decoder=T_decoder,
                                 assembler=assembler,
                                 vocab_question_file=vocab_question_file,
                                 vocab_answer_file=vocab_answer_file,
                                 prune_filter_module=prune_filter_module)

    num_vocab_txt = data_reader_tst.batch_loader.vocab_dict.num_vocab
    num_vocab_nmn = len(assembler.module_names)
    num_choices = data_reader_tst.batch_loader.answer_dict.num_vocab

    # Network inputs
    input_seq_batch = tf.placeholder(tf.int32, [None, None])
    seq_length_batch = tf.placeholder(tf.int32, [None])
    image_feat_batch = tf.placeholder(tf.float32, [None, H_feat, W_feat, D_feat])
    expr_validity_batch = tf.placeholder(tf.bool, [None])

    nmn3_model_tst = NMN3Model(
        image_feat_batch, input_seq_batch,
        seq_length_batch, T_decoder=T_decoder,
        num_vocab_txt=num_vocab_txt, embed_dim_txt=embed_dim_txt,
        num_vocab_nmn=num_vocab_nmn, embed_dim_nmn=embed_dim_nmn,
        lstm_dim=lstm_dim, num_layers=num_layers,
        assembler=assembler,
        encoder_dropout=False,
        decoder_dropout=False,
        decoder_sampling=False,
        num_choices=num_choices)

    print("Restoring session...")
    snapshot_saver = tf.train.Saver(max_to_keep=None)
    snapshot_saver.restore(sess, snapshot_file)

    # The model for testing
    all_expr_list, all_sorted_modules, module_lens = run_test(data_reader_tst, save_file, eval_output_file)

    for x in all_sorted_modules:
        if len(x) == 2:
            print(x)
