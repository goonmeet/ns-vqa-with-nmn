export PYTHONPATH=.
python tools/preprocess_questions.py \
    --input_questions_json /scratch/bajaj.32/CLEVR_DATA/CLEVR_train_questions.json \
    --output_h5_file /scratch/bajaj.32/CLEVR_DATA/ns-vqa/reason/clevr_h5/clevr_train_questions.h5 \
    --output_vocab_json /scratch/bajaj.32/CLEVR_DATA/ns-vqa/reason/clevr_h5/clevr_vocab.json
