import os
import sys
import csv
import argparse
import random

import numpy as np
import pandas as pd
import scipy as sp
from utils import ALL_AAS

random.seed(7)

def generator(changed_aas, start_point, end_point, generating_num, seqs_file, output_file, sampling_rate):
    sequences = []
    if (end_point - start_point) < changed_aas:
        raise ValueError(f"number of available aas are less than the desired number of aas.")
    else:
        df = pd.read_csv(seqs_file, encoding='unicode_escape', sep=',')
        org_seqs = df['sequence'].to_list()
        seq_seeds = random.sample(org_seqs, round(sampling_rate * len(org_seqs)))
        # print(seq_seeds)
        # print(type(seq_seeds))
        i = 0
        while len(sequences) < generating_num and i < 100000:
            seq_seed = random.sample(seq_seeds, 1)[0]
            end_point = len(seq_seed) if end_point > len(seq_seed) else end_point
            start_point = 0 if start_point > end_point else start_point
            print(f"segment: ({start_point}, {end_point}).")
            # Get a random number for changeable number
            changed_num = random.choice(range(1, changed_aas))
            changeable_idx = random.sample(range(start_point,  end_point), changed_num)
            seq = [random.choice(ALL_AAS) if idx in changeable_idx else x for idx, x in enumerate(seq_seed)]
            if seq == seq_seed:
                pass
            else:
                sequences.append(''.join(seq))
            i+=1
    df_seq = pd.DataFrame({'sequence': sequences})
    df_seq.to_csv(output_file, index=False)

    return

def main():
    parser = argparse.ArgumentParser(prog="Data generator")

    parser.add_argument("--changed_aa_num", type=int, required=True, default=100,
                        help="the number of aas to be changed.")
    parser.add_argument("--start_point", type=int, required=True, default=0,
                        help="The starting point of the changed segment.")
    parser.add_argument("--end_point", type=int, required=True, default=-1,
                        help="The ending point of the changed segment.")
    parser.add_argument("--sequence_number", type=int, required=True, default=1000,
                        help="The number of sequences to be generated.")
    parser.add_argument("--sequence_file_path", type=str, required=True, default=1000,
                        help="The pathname of sequences file.(.csv)")
    parser.add_argument("--sequence_output_file_path", type=str, required=True, default=1000,
                        help="The pathname of sequences file.(.csv)")
    parser.add_argument("--sample_rate", type=float, required=False, default=0.5,
                        help="sample_rate")

    args = parser.parse_args()

    generator(args.changed_aa_num,
              args.start_point,
              args.end_point,
              args.sequence_number,
              args.sequence_file_path,
              args.sequence_output_file_path,
              args.sample_rate)

if __name__ == "__main__":
    main()
