# learning_CAR_sequence

#### Introduction
This is a repo for course(ECE2195) project, the project goal is using generative model to design the sequence of Chimeric Antigen Receptors' intracellular domain variables. In this project, we used the dataset from journel(Shangying Wang et al., 2022) to fine-tune the protein sequence model (ProteinBERT) and use the model to inference the phenotypes that CAR would lead to. We choose the cytotoxicity (detailed calucation could be checked in journel) of the T cells as our target phenotype for design. In this project, we combined Variational Autoencoder (VAE) and convolutional neural network to generate the sequences. 
