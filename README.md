# learning_CAR_sequence

### Introduction
This is a repo for course(ECE2195) project, the project goal is using generative model to design the sequence of Chimeric Antigen Receptors' intracellular domain variables. In this project, we used the dataset from journel(Shangying Wang et al., 2022) to fine-tune the protein sequence model (ProteinBERT) and use the model to inference the phenotypes that CAR would lead to. We choose the cytotoxicity (detailed calucation could be checked in journel) of the T cells as our target phenotype for design. In this project, we combined Variational Autoencoder (VAE) and convolutional neural network to generate the sequences. 

### Repo structure
The repo of learning CAR sequence are seperated into two parts. The datasets are from three journal, correspondingly, and we only used the first dataset in this project.
```bash
data
├── motif_dataset1
│   ├── CAR_sequence.xlsx
│   └── science_abq0225_data_s1_to_s3
│       ├── CAR_sequence.test.csv
│       ├── CAR_sequence.train.csv
│       ├── science.abq0225_data_s1_class.csv
├── motif_dataset2
│   └── 41551_2022_896_MOESM4_ESM (1).xlsx
└── motif_dataset3
```
The code part is seperated into predict(fine tuning the protein language model), inference(augment the dataset), design(generate the sequence using vae):
