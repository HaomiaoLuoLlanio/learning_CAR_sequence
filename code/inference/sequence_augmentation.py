import os
import sys
import pickle
import argparse

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from tensorflow import keras

from utils import InputEncoder

def data_maker(seqs, model_name, model, tokenizer, max_length = 512):
    if model_name == "protein_bert":
        X = tokenizer.encode_X(seqs, max_length)
        y_pred = model.predict(X, batch_size=128)
        return y_pred
    else:
        NotImplementedError("The other models will be added soon...")


def main():
    parser = argparse.ArgumentParser(prog="Data generator")

    parser.add_argument("--model", type=str, required=True, default="protein_bert",
                        help="The directory of model to inference the label of the sequence.")
    parser.add_argument("--model_dir", type=str, required=True, default=None,
                        help="The directory of model to inference the label of the sequence.")
    parser.add_argument("--tokenizer_dir", type=str, required=True, default=None,
                        help="The directory of model tokenizer to inference the label of the sequence.")
    parser.add_argument("--max_length", type=int, required=False, default=280,
                        help="The maximum number of sequence length the model encodes.")
    parser.add_argument("--sequence_file_path", type=str, default=None,
                        help="The path of the sequences to be annotated.(.txt)")
    parser.add_argument("--save_path", type=str, required=True, default=None,
                        help="The annotated file path.(.csv)")
    parser.add_argument("--phenotype_annotated", type=str, required=True, default=None,
                        help="The column name appears in csv output file.")

    args = parser.parse_args()

    # Choose the model
    if args.model == "protein_bert":
        # Load model
        inference_model = keras.models.load_model(args.model_dir)
        # Load tokenizer
        with open(args.tokenizer_dir, 'rb') as f:
            input_encoder = pickle.load(f)

        # loop the file
        seqs = []
        df_seq = pd.read_csv(args.sequence_file_path, index_col=None)
        for seq in df_seq['sequence'].to_list():
            seqs.append(seq.replace(' ', '').strip())

        annotations = data_maker(seqs=seqs,
                                 model_name=args.model,
                                 model=inference_model,
                                 tokenizer=input_encoder,
                                 max_length=args.max_length)

        # Convert softmax(logits) to annotations
        annotations = np.argmax(annotations, axis=1).tolist()
        df_annotations = pd.DataFrame({'sequence': seqs, args.phenotype_annotated: annotations})
        df_annotations.to_csv(args.save_path, index=False)

    elif args.model == "ensemble":
        NotImplementedError("ensemble method for inference will be added soon...")
    else:
        NotImplementedError("other models will be added soon...")



if __name__ == "__main__":
    main()

