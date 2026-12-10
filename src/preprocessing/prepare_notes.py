import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm
from transformers import (AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer,
                          BioGptForCausalLM, BioGptTokenizer, BitsAndBytesConfig)

from paths import processed_data_path, embedding_path as out_dir

device = "cuda" if torch.cuda.is_available() else "cpu"

# Define tokenizer and model mapping
tokenizer_mapping = {
    "microsoft/biogpt": BioGptTokenizer,
    "yikuan8/Clinical-Longformer": AutoTokenizer,
    "emilyalsentzer/Bio_ClinicalBERT": AutoTokenizer,
    "medicalai/ClinicalBERT": AutoTokenizer,
    "ruslanmv/Medical-Llama3-8B": AutoTokenizer,
}
model_mapping = {
    "microsoft/biogpt": BioGptForCausalLM,
    "yikuan8/Clinical-Longformer": AutoModelForMaskedLM,
    "emilyalsentzer/Bio_ClinicalBERT": AutoModel,
    "medicalai/ClinicalBERT": AutoModel,
    "ruslanmv/Medical-Llama3-8B": AutoModelForCausalLM,
}

parser = argparse.ArgumentParser()
parser.add_argument("llm_type", choices=list(tokenizer_mapping))
parser.add_argument("note_type")
parser.add_argument("max_length", type=int)
parser.add_argument("batch_size", type=int)
args = parser.parse_args()

revisions = {
    "microsoft/biogpt": "eb0d815e95434dc9e3b78f464e52b899bee7d923",
    "yikuan8/Clinical-Longformer": "5e2ebe8f6e98d4751eaf71a8514e0edbe73989a2",
    "emilyalsentzer/Bio_ClinicalBERT": "d5892b39a4adaed74b92212a44081509db72f87b",
    "medicalai/ClinicalBERT": "f7c7f65227cb311f33a79c24858d875876d478ac",
    "ruslanmv/Medical-Llama3-8B": "82cb0a9d1d30a9532253d21c2793f7163535357b",
}
revision = {"revision": revisions[args.llm_type]}
out_dir.mkdir(exist_ok=True)
tokenizers = {args.llm_type: tokenizer_mapping[args.llm_type].from_pretrained(args.llm_type, **revision)}

# Adaptive Pooling Layer (only needed for Longformer/BioGPT)
pool_layer = nn.AdaptiveAvgPool1d(1).to(device)


# Function to extract embeddings
def extract_embeddings(llm_type, note_type, max_length, batch_size=32):
    # check if embeddings already exist
    embedding_filename = f"note_embeddings_{note_type}_{llm_type.replace('/', '_')}.npy"
    save_path = os.path.join(out_dir, embedding_filename)
    if os.path.exists(save_path):
        print(f"Embeddings already exist at {save_path}")
        return

    if llm_type not in tokenizer_mapping:
        raise ValueError(f"Invalid LLM type: {llm_type}")

    tokenizer = tokenizers[llm_type]  # Use preloaded tokenizer

    # Load model once per function call
    if llm_type == "ruslanmv/Medical-Llama3-8B":
        # Load the Llama model with 8-bit quantization.
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,  # Further compression
        )
        # Load model with quantization
        model = model_mapping[llm_type].from_pretrained(
            llm_type,
            **revision,
            quantization_config=bnb_config,  # Apply quantization
            device_map="auto",
            output_hidden_states=True,
        )
    else:
        model = model_mapping[llm_type].from_pretrained(llm_type, **revision, output_hidden_states=True).eval().to(device)

    # Ensure parameters are frozen
    for param in model.base_model.parameters():
        param.requires_grad = False

    # Load dataset
    df = pd.read_csv(os.path.join(processed_data_path, "deep_notes.csv"))
    df[note_type] = df[note_type].fillna("No note")

    # Store embeddings as a CPU tensor list
    all_embeddings = []

    def encode_batch(text_list):
        """ Encode a batch of texts into fixed-size embeddings. """
        with torch.no_grad():
            encoded_input = tokenizer(
                text_list,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(device)

            output = model(**encoded_input)

            # Extract embeddings safely
            if llm_type == "emilyalsentzer/Bio_ClinicalBERT" and note_type == "hpi":
                embeddings = output.last_hidden_state.mean(dim=1).detach()
            elif llm_type in ["emilyalsentzer/Bio_ClinicalBERT", "medicalai/ClinicalBERT"]:
                embeddings = output.pooler_output.detach() if hasattr(output,
                                                                      "pooler_output") else output.last_hidden_state[:,
                                                                                            0, :].detach()

            elif llm_type in ["microsoft/biogpt", "yikuan8/Clinical-Longformer"]:
                hidden_states = output.hidden_states[1]  # Use second hidden state
                embeddings = pool_layer(hidden_states.permute(0, 2, 1)).squeeze(-1).detach()
            elif llm_type in ["ruslanmv/Medical-Llama3-8B"]:
                hidden_states = output.hidden_states[-1]  # Last layer hidden states
                embeddings = hidden_states.mean(dim=1).squeeze().detach()

            # Move to CPU to free GPU memory
            return embeddings.cpu()

    # Encode texts in batches
    for i in tqdm(range(0, len(df), batch_size)):
        batch_texts = df[note_type].iloc[i: i + batch_size].tolist()
        batch_embeddings = encode_batch(batch_texts)

        # Convert to numpy and store in CPU memory
        all_embeddings.append(batch_embeddings.numpy())

        # Free GPU memory
        del batch_embeddings
        torch.cuda.empty_cache()

    # Stack all embeddings into a single array
    embeddings = np.vstack(all_embeddings)

    # Save embeddings
    np.save(save_path, embeddings)

    print(f"Precomputed text embeddings saved as {embedding_filename}!")

    # Delete model to release GPU memory
    del model
    torch.cuda.empty_cache()


extract_embeddings(args.llm_type, args.note_type, args.max_length, args.batch_size)
