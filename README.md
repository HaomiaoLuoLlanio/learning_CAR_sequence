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
```bash
code
├── design
│   ├── figures
│   │   ├── CARVae_training_loss.png
│   │   ... # The other figures by running with different configs
│   ├── inference.ipynb # demo code
│   ├── inference.py # deprated
│   ├── model
│   │   └── vae
│   │       ... # model params file
│   ├── model.py # VAE model definition
│   ├── trainer.py # VAE training script
│   └── training.sh # VAE training interface
├── inference
│   ├── __pycache__
│   │   └── utils.cpython-310.pyc
│   ├── data
│   │   ... # augmented data file
│   ├── data_augment.sh 
│   ├── sequence_augmentation.py
│   ├── sequence_generation.py
│   └── utils.py
├── legacy
│   ... # from other authors
├── predict
│   ├── baseline_1_CNN_LSTM_grid_search_cytotoxicity_1.ipynb # ensemble method to predict
│   ├── fine_tuning.py 
│   ├── fine_tuning_class.ipynb
│   ├── fine_tuning_class_log1p.ipynb # fine tuning proteinBERT
│   ├── inference
│   │   ├── proteinbert 
│   │   │   ... # model params file
│   │   └── proteinbert_input_encoder.pkl # model tokenizer file
│   └── protein_bert
│       └── proteinbert
│           └── tensorboard # 
└── protein_bert
    └── proteinbert
        └── tensorboard

```
### Dependency
python>=3.9, numpy==1.26.4, pandas==2.2.2, tensorflow==2.17.0
