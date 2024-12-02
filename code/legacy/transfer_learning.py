import tensorflow as tf

# Data preprocessing 
def data_encoder(sequences, labels, tokenizer, max_length):
    input_ids_list = []
    attention_mask_list = []
    label_list = []

    for sequence, label in zip(sequences, labels):
        
        encoding = tokenizer.encode_plus(
            sequence,
            add_special_tokens=True,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=False,
        )