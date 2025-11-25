import os
import pickle
import numpy as np

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
input_file_path = 'human_mitochondrial_genomes.fasta' # Ensure this file is in the root or update path
target_length = 16640 # Padded length as decided for Flash Attention efficiency
train_fraction = 0.9

# DNA Vocab
DNA_VOCAB = ["A", "C", "G", "T", "N", "<PAD>", "<BOS>", "<EOS>"]
# We need a simple mapping
stoi = {ch: i for i, ch in enumerate(DNA_VOCAB)}
itos = {i: ch for i, ch in enumerate(DNA_VOCAB)}

def encode(s):
    """
    Encodes a string into a list of integers.
    Handles standard DNA chars. Maps unknown chars to 'N'.
    """
    return [stoi.get(c.upper(), stoi['N']) for c in s]

def decode(l):
    """
    Decodes a list of integers back to a string.
    """
    return ''.join([itos[i] for i in l])

def load_fasta(file_path):
    """
    Reads sequences from a FASTA file.
    Adapted from vanilla_implementation.py
    """
    sequences = []
    current = []
    try:
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current:
                        sequences.append("".join(current))
                        current = []
                else:
                    current.append(line)
        if current:
            sequences.append("".join(current))
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return []
    return sequences

def process_and_save():
    print(f"Loading sequences from {input_file_path}...")
    sequences = load_fasta(input_file_path)
    print(f"Found {len(sequences)} sequences.")
    
    if len(sequences) == 0:
        return

    # Create a monolithic array for training
    # Each sequence will be padded to exactly `target_length`
    
    all_tokens = []
    
    pad_token = stoi["<PAD>"]
    
    print("Tokenizing and padding sequences...")
    for seq in sequences:
        # 1. Tokenize
        tokens = encode(seq)
        
        # 2. Pad or Crop to target_length
        # Ideally, mtDNA is ~16569, so we usually just PAD.
        if len(tokens) > target_length:
            # Crop if weirdly long (shouldn't happen for standard mtDNA)
            tokens = tokens[:target_length]
        else:
            # Pad
            padding_needed = target_length - len(tokens)
            tokens.extend([pad_token] * padding_needed)
            
        all_tokens.extend(tokens)
        
    all_tokens = np.array(all_tokens, dtype=np.uint16)
    
    # Create train/val split
    # We split by SEQUENCE count, not just raw token cut, to avoid splitting a genome in half
    # But since we flattened it, we can just split at (N_seqs * fraction) * target_length
    
    n_sequences = len(sequences)
    n_train_seqs = int(n_sequences * train_fraction)
    
    split_idx = n_train_seqs * target_length
    
    train_data = all_tokens[:split_idx]
    val_data = all_tokens[split_idx:]
    
    print(f"Train tokens: {len(train_data)} ({len(train_data)//target_length} sequences)")
    print(f"Val tokens: {len(val_data)} ({len(val_data)//target_length} sequences)")
    
    # Save to binary files
    train_data.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
    val_data.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))
    
    # Save meta info for train.py
    meta = {
        'vocab_size': len(DNA_VOCAB),
        'itos': itos,
        'stoi': stoi,
    }
    with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
        
    print("Done. Saved train.bin, val.bin, and meta.pkl")

if __name__ == '__main__':
    process_and_save()

