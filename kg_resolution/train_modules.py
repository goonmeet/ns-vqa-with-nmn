import os
import pdb
import json
import modules
import numpy as np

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

image_feat_directory = '/users/PAS1197/osu10691/n2nmn/exp_clevr/clevr-dataset/vgg_pool5'
imdb_file_train = '/users/PAS1197/osu10691/n2nmn/exp_clevr/data/imdb/imdb_trn.npy'
imdb_file_val = '/users/PAS1197/osu10691/n2nmn/exp_clevr/data/imdb/imdb_val.npy'

val_imdb = np.load(imdb_file_val, allow_pickle=True)
train_imdb = np.load(imdb_file_train, allow_pickle=True)


# Module parameters
H_feat = 10
W_feat = 15
D_im_feat = 512
Batch_size = 1
Att_map_dim = 512
D_txt_feat = 300
embed_dim_nmn = 300
lstm_dim = 512
num_layers = 2
encoder_dropout = False
decoder_dropout = False
decoder_sampling = True
T_encoder = 45
T_decoder = 10
N = 64
prune_filter_module = True


find_module = modules.FindModule(H_feat, W_feat, D_im_feat, D_txt_feat, Att_map_dim, Batch_size)

opt = TestOptions().parse()
loader = get_dataloader(opt, 'val')
executor = get_executor(opt)
ns_vqa_reason_model = Seq2seqParser(opt)


for example in val_imdb:
    print(example)
    # load one feature map to peek its size
    image_file_name = os.path.basename(example['feature_path'])
    image_feat_path = os.path.join(image_feat_directory, 'val', image_file_name)
    feats = np.load(image_feat_path)
    pdb.set_trace()
    find_module(feats)
    pdb.set_trace()

for example in train_imdb:
    print(example)
    pdb.set_trace()
    # load one feature map to peek its size
    image_file_name = os.path.basename(example['feature_path'])
    image_feat_path = os.path.join(image_feat_directory, 'train', image_file_name)
    feats = np.load(image_feat_path)
    #self.feat_H, self.feat_W, self.feat_D = feats.shape[1:]
