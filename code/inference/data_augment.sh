#!/bin/bash

generated_sequence_file="./data/CAR_generated_sequence.csv"
echo "Generate the sequences..."

which python

python sequence_generation.py --changed_aa_num 80 \
                              --start_point 0 \
                              --end_point 150 \
                              --sequence_number 1500 \
                              --sequence_file_path ../../data/motif_dataset1/science_abq0225_data_s1_to_s3/CAR_sequence.train.csv \
                              --sequence_output_file_path "$generated_sequence_file" \
                              --sample_rate 0.5 \

echo "Annotate the seuqences..."

python sequence_augmentation.py --model protein_bert \
                                --model_dir ../predict/inference/proteinbert \
                                --tokenizer_dir ../predict/inference/proteinbert_input_encoder.pkl \
                                --max_length 512 \
                                --sequence_file_path "$generated_sequence_file" \
                                --save_path ./annotated_sequences.csv \
                                --phenotype_annotated 'cytotoxicity scaled class'