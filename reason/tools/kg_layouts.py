import os
import pdb
import json
import argparse
import numpy as np
import tensorflow as tf

val_questions_file_path = "/fs/scratch/PAS0166/CLEVR_DATA/CLEVR_v1.0/questions/CLEVR_val_questions.json"
layout_vocab_file_path = "/users/PAS1197/osu10691/ns-vqa-with-nmn/nmn_dependencies/vocabulary_layout.txt"

val_questions = json.load(open(val_questions_file_path, "r"))["questions"]
layout_vocab = [x.strip() for x in open(layout_vocab_file_path, "r").readlines()]

print(layout_vocab)

layout_vocab_cleaned = []
for vocab in layout_vocab:
    layout_vocab_cleaned.append(vocab.strip("_").lower())

def get_all_functions(questions):
    all_functions = set()
    for question_data in val_questions:
        for step in question_data["program"]:
            # print(step)
            if step["function"] not in layout_vocab_cleaned:
                all_functions.add(step["function"])
    return all_functions

all_functions = get_all_functions(val_questions)

# all_functions = ['_Scene', '_Find', '_Filter', '_FindSameProperty', '_Transform', \
#     '_And', '_Or', '_Exist', '_Count', '_EqualNum', '_MoreNum', '_LessNum', \
#     '_SameProperty', '_Describe', '<eos>']

mapping_of_functions_to_layout_vocab = {
     "equal_size" : "_SameProperty",
     "filter_size" : "_Filter",
     "query_material" : "_FindSameProperty",
     "filter_material" : "_Filter",
     "union" : "_Or",
     "filter_color" : "_Filter",
     "same_color" : "_SameProperty",
     "same_size" : "_SameProperty",
     "same_shape" : "_SameProperty",
     "same_material" : "_SameProperty",
     "equal_color" : "_SameProperty",
     "query_size" : "_FindSameProperty",
     "query_shape" : "_FindSameProperty",
     "unique" : "_Describe",
     "equal_shape" : "_SameProperty",
     "query_color" : "_FindSameProperty",
     "relate" : "_Describe",
     "greater_than" : "_MoreNum",
     "intersect" : "_And",
     "filter_shape" : "_Filter",
     "less_than" : "_LessNum",
     "equal_material" : "_SameProperty" ,
     "equal_integer" : "_EqualNum"
}


parser = argparse.ArgumentParser()
parser.add_argument('--exp_name', required=True)
parser.add_argument('--snapshot_name', required=True)
parser.add_argument('--test_split', required=True)
parser.add_argument('--gpu_id', type=int, default=0)
args = parser.parse_args()

gpu_id = args.gpu_id  # set GPU id to use
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


# Start the session BEFORE importing tensorflow_fold
# to avoid taking up all GPU memory
sess = tf.Session(config=tf.ConfigProto(
    gpu_options=tf.GPUOptions(allow_growth=True),
    allow_soft_placement=False, log_device_placement=False))


from models_clevr.nmn3_assembler import Assembler
from models_clevr.nmn3_model import NMN3Model
from util.clevr_train.data_reader import DataReader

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

exp_name = args.exp_name
snapshot_name = args.snapshot_name
tst_image_set = args.test_split
snapshot_file = './exp_clevr/tfmodel/%s/%s' % (exp_name, snapshot_name)

# Data files
vocab_question_file = './exp_clevr/data/vocabulary_clevr.txt'
vocab_layout_file = './exp_clevr/data/vocabulary_layout.txt'
vocab_answer_file = './exp_clevr/data/answers_clevr.txt'

imdb_file_tst = './exp_clevr/data/imdb/imdb_%s.npy' % tst_image_set

save_file = './exp_clevr/results/%s/%s.%s.txt' % (exp_name, snapshot_name, tst_image_set)
os.makedirs(os.path.dirname(save_file), exist_ok=True)
eval_output_file = './exp_clevr/eval_outputs/%s/%s.%s.txt' % (exp_name, snapshot_name, tst_image_set)
os.makedirs(os.path.dirname(eval_output_file), exist_ok=True)

assembler = Assembler(vocab_layout_file)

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

# The model for testing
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

snapshot_saver = tf.train.Saver(max_to_keep=None)
snapshot_saver.restore(sess, snapshot_file)
