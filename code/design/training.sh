#!/bin/bash

# Initialize the environment
#conda activate tf217

echo "Training VAE for CAR sequence.."
which python

PHENOTYPE="cytotoxicity scaled"
# PHENOTYPE="cytotoxicity label"
# PHENOTYPE="cytotoxicity class"
TRAIN_SET="../../data/motif_dataset1/science_abq0225_data_s1_to_s3/CAR_sequence.train.csv"
TEST_SET="../../data/motif_dataset1/science_abq0225_data_s1_to_s3/CAR_sequence.test.csv"

#TRAIN_SET="../inference/data/CAR_sequences_augmented_500.train.csv"
#TEST_SET="../inference/data/CAR_sequences_augmented.test.csv"
# Training the VAE
python trainer.py --epochs 150 \
                  --learning_rate 0.001 \
                  --batch_size 8 \
                  --max_length 128 \
                  --encoder one-hot \
                  --train_data_dir "$TRAIN_SET" \
                  --test_data_dir "$TEST_SET" \
                  --phenotype "$PHENOTYPE" \

#conda deactivate
