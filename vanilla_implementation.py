"""
Clean GPT-2 Implementation from Scratch
=======================================

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math



# ============================================================================
# CONFIGURATION
# ============================================================================

DNA_VOCAB = ("A", "C", "G", "T", "N", "<PAD>", "<BOS>", "<EOS>")

GPT_CONFIG_SMALL = {
    "vocab_size": len(DNA_VOCAB),
    "context_length": 512,
    "emb_dim": 256,        # REDUCED from 768
    "n_heads": 8,          # REDUCED from 12
    "n_layers": 6,         # REDUCED from 12
    "drop_rate": 0.1,      # Increased dropout for small data
    "qkv_bias": True,
    "pad_id": DNA_VOCAB.index("<PAD>")
}
GPT_CONFIG_124M = {
    "vocab_size": len(DNA_VOCAB),  # DNA vocab: A, C, G, T, N, <PAD>, <BOS>, <EOS>
    "context_length": 512, # Context length (adjust later for full mtDNA)
    "emb_dim": 768,         # Embedding dimension
    "n_heads": 12,          # Number of attention heads
    "n_layers": 12,         # Number of layers
    "drop_rate": 0.0,       # Dropout rate
    "qkv_bias": True,      # Query, key, value bias
    "pad_id": DNA_VOCAB.index("<PAD>")
}


# ============================================================================
# TOKENIZER (DNA single-nucleotide)
# ============================================================================

class SimpleDNATokenizer:
    """Simple character-level tokenizer for DNA bases at single-nucleotide resolution.

    Supported tokens: "A", "C", "G", "T", "N", "<PAD>"
    - Unknown characters map to "N".
    - Padding uses "<PAD>".
    """

    def __init__(self, tokens=DNA_VOCAB):
        self.tokens = list(tokens)
        self.char_to_id = {ch: i for i, ch in enumerate(self.tokens)}
        self.id_to_char = {i: ch for ch, i in self.char_to_id.items()}
        self.pad_token = "<PAD>"
        self.pad_id = self.char_to_id[self.pad_token]
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.bos_id = self.char_to_id[self.bos_token]
        self.eos_id = self.char_to_id[self.eos_token]
        self.n_vocab = len(self.tokens)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False):
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            ch_up = ch.upper()
            if ch_up in self.char_to_id:
                ids.append(self.char_to_id[ch_up])
            else:
                ids.append(self.char_to_id["N"])  # map unknowns to N
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        chars = []
        for i in ids:
            # skip PAD tokens in decoding
            if i == self.pad_id or i == self.bos_id or i == self.eos_id:
                continue
            chars.append(self.id_to_char.get(int(i), "N"))
        return "".join(chars)


def text_to_token_ids(text, tokenizer):
    """Convert text to token IDs."""
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # add batch dimension
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    """Convert token IDs back to text."""
    flat = token_ids.squeeze(0)  # remove batch dimension
    return tokenizer.decode(flat.tolist())


# ============================================================================
# ATTENTION MECHANISM
# ============================================================================

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Reshape for multi-head attention
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose for attention computation
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention with causal mask
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec

# ============================================================================
# LAYER NORMALIZATION
# ============================================================================

class LayerNorm(nn.Module):
    """Layer normalization implementation."""

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


# ============================================================================
# FEEDFORWARD NETWORK
# ============================================================================

class GELU(nn.Module):
    """GELU activation function."""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

class FeedForward(nn.Module):
    """Feedforward neural network."""

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),  # Expansion
            GELU(),  # Activation
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),  # Contraction
        )

    def forward(self, x):
        return self.layers(x)


# ============================================================================
# TRANSFORMER BLOCK
# ============================================================================

class TransformerBlock(nn.Module):
    """Transformer block with self-attention and feedforward layers."""

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Self-attention with residual connection
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # Feedforward with residual connection
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


# ============================================================================
# GPT MODEL
# ============================================================================

class GPTModel(nn.Module):
    """GPT-2 model implementation."""

    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # Expose pad_id for loss masking if provided in config
        self.pad_id = cfg.get("pad_id", None)

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, return_hidden: bool = False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        if return_hidden:
            return logits, x  # x are contextual embeddings (batch, seq, emb_dim)
        return logits


# ============================================================================
# DATASET AND DATA LOADING
# ============================================================================

class GPTDatasetV1(Dataset):
    """Dataset for GPT training."""

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        for i in range(0, len(txt) - max_length, stride):
            input_chunk = txt[i:i + max_length]
            target_chunk = txt[i + 1:i + max_length + 1]

            input_ids = tokenizer.encode(input_chunk)
            target_ids = tokenizer.encode(target_chunk)

            self.input_ids.append(torch.tensor(input_ids))
            self.target_ids.append(torch.tensor(target_ids))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


class GPTSequenceWindowDataset(Dataset):
    """Sliding-window dataset over multiple DNA sequences.

    Each sequence is optionally wrapped with BOS/EOS. Windows are created per sequence
    with the given max_length and stride. Windows shorter than max_length are kept
    (collate_fn will pad), targets are next-token shifted.
    """

    def __init__(self, sequences, tokenizer: SimpleDNATokenizer, max_length: int, stride: int, add_bos_eos: bool = True):
        self.input_ids = []
        self.target_ids = []
        for seq in sequences:
            seq = seq.strip().upper()
            if not seq:
                continue
            ids = tokenizer.encode(seq, add_bos=add_bos_eos, add_eos=add_bos_eos)
            if len(ids) < 2:
                continue
            start = 0
            while start < len(ids) - 1:
                end = min(start + max_length, len(ids) - 1)
                inp = ids[start:end]
                tgt = ids[start + 1:end + 1]
                self.input_ids.append(torch.tensor(inp, dtype=torch.long))
                self.target_ids.append(torch.tensor(tgt, dtype=torch.long))
                if end == len(ids) - 1:
                    break
                start += stride

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def collate_fn_dna(batch, pad_id: int):
    inputs, targets = zip(*batch)
    max_len = max(x.size(0) for x in inputs)
    padded_inputs = []
    padded_targets = []
    for inp, tgt in zip(inputs, targets):
        pad_len = max_len - inp.size(0)
        if pad_len > 0:
            inp = torch.cat([inp, torch.full((pad_len,), pad_id, dtype=torch.long)], dim=0)
            tgt = torch.cat([tgt, torch.full((pad_len,), pad_id, dtype=torch.long)], dim=0)
        padded_inputs.append(inp)
        padded_targets.append(tgt)
    return torch.stack(padded_inputs, dim=0), torch.stack(padded_targets, dim=0)


def load_fasta(file_path: str):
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
        sequences = []
    return sequences


def read_fasta_limited(filepath, limit):
    """Reads a limited number of sequences from a FASTA file."""
    sequences = []
    current_sequence = ""
    count = 0
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_sequence:
                    sequences.append(current_sequence)
                    count += 1
                    if count >= limit:
                        break
                    current_sequence = ""
                else:
                    current_sequence = "" # Reset for new sequence
            else:
                current_sequence += line
        if current_sequence and count < limit:
            sequences.append(current_sequence)
            count += 1
    return sequences

def create_dataloader_v1(txt, batch_size=8, max_length=256, stride=512,
                        shuffle=True, drop_last=True, num_workers=0):
    """Create a data loader for GPT training."""
    tokenizer = SimpleDNATokenizer()
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader


def create_dataloader_from_fasta(sequences, batch_size=8, max_length=512, stride=512,
                                 shuffle=True, drop_last=False, num_workers=0, add_bos_eos=True):
    tokenizer = SimpleDNATokenizer()
    # sequences = read_fasta_limited(filepath, 500)
    dataset = GPTSequenceWindowDataset(sequences, tokenizer, max_length, stride, add_bos_eos=add_bos_eos)
    collate = lambda batch: collate_fn_dna(batch, pad_id=tokenizer.pad_id)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        collate_fn=collate
    )
    return dataloader, tokenizer

def count_tokens_in_dataloader(dataloader):
    """Counts the total number of tokens in a dataloader, ignoring padding."""
    total_tokens = 0
    # Get pad_id from DNA_VOCAB (consistent with our tokenizer)
    pad_id = DNA_VOCAB.index("<PAD>")
    
    for input_batch, _ in dataloader:
        # Count tokens that are not padding
        total_tokens += (input_batch != pad_id).sum().item()
    
    return total_tokens

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def calc_loss_batch(input_batch, target_batch, model, device):
    """Calculate loss for a batch."""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    # Ignore PAD tokens in loss
    pad_id = getattr(model, "pad_id", None)
    ignore_index = pad_id if pad_id is not None else -100
    loss = F.cross_entropy(logits.flatten(0, 1), target_batch.flatten(), ignore_index=ignore_index)
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Calculate average loss over a data loader."""
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Evaluate model on training and validation sets."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss

def train_model_simple(model, train_loader, val_loader, optimizer, device,
                      num_epochs, eval_freq, eval_iter, start_context, tokenizer, scheduler=None):
    """Simple training loop for GPT model."""
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Add this
            optimizer.step()

            # Step the scheduler after optimizer.step()
            if scheduler is not None:
                scheduler.step()  # ADD THIS

            tokens_seen += input_batch.numel()
            global_step += 1

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(f"Step {global_step} | Train loss: {train_loss:.3f} | Val loss: {val_loss:.3f}")

                # Generate sample text
                generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


# ============================================================================
# TEXT GENERATION
# ============================================================================

def generate_text_simple(model, idx, max_new_tokens, context_size, eos_id=None):
    """Generate text using the model."""
    for _ in range(max_new_tokens):
        # Crop context if it exceeds supported size
        idx_cond = idx[:, -context_size:]

        # Get predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus on last time step
        logits = logits[:, -1, :]

        # Get next token
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)

        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)

        # Early exit if EOS token is generated for every sequence in the batch
        if eos_id is not None and torch.all(idx_next.squeeze(-1) == eos_id):
            break

    return idx

def generate_and_print_sample(model, tokenizer, device, start_context):
    """Generate and print a sample text."""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size,
            eos_id=tokenizer.eos_id
        )

    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(f"Generated: {decoded_text.replace(chr(10), ' ')}")
    model.train()


# ============================================================================
#  USAGE
# ============================================================================
import random
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

if __name__ == "__main__":
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load FASTA data
    # Update this path to your FASTA file location
    fasta_filepath = "/content/human_mitochondrial_genomes.fasta"  # Update this path as needed
    limited_sequences = read_fasta_limited(fasta_filepath, 500)
    print(f"Read {len(limited_sequences)} sequences from {fasta_filepath}")

    # Initialize DNA tokenizer
    tokenizer = SimpleDNATokenizer()

    # Create model
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_SMALL)
    model.to(device)

    num_epochs = 15

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,           # Slightly higher LR
        weight_decay=0.01,  # Less regularization
        betas=(0.9, 0.95)
    )
    # optimizer = torch.optim.AdamW(
    # model.parameters(),
    # lr=3e-4,  # Lower initial LR
    # weight_decay=0.1,
    # betas=(0.9, 0.95)  # Adjusted betas for stability
    # )
    # optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)  # Lower LR

    random.seed(42)  # For reproducibility

    train_ratio = 0.90  # 90% train, 10% validation
    split_idx = int(train_ratio * len(limited_sequences))

    train_sequences = limited_sequences[:split_idx]  # ~450 sequences
    val_sequences = limited_sequences[split_idx:]     # ~50 sequences

    print(f"Training sequences: {len(train_sequences)}")
    print(f"Validation sequences: {len(val_sequences)}")

    # Create data loaders with separate sequences (BOS/EOS will mark boundaries)
    torch.manual_seed(123)
    train_loader, _ = create_dataloader_from_fasta(train_sequences, batch_size=8, max_length=512, stride=512,
                                                  shuffle=True, drop_last=True, num_workers=0, add_bos_eos=True)
    val_loader, tokenizer = create_dataloader_from_fasta(val_sequences, batch_size=8,max_length=512, stride=512,
                                                        shuffle=False, drop_last=False, num_workers=0, add_bos_eos=True)

    # total_steps = len(train_loader) * num_epochs
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    steps_per_epoch = len(train_loader)
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=steps_per_epoch,  # Reset every epoch
        T_mult=1,             # Keep constant
        eta_min=1e-6          # Minimum LR
    )


    # # Example DNA-like text for training (toy example)
    # sample_text = limited_sequences

    # # Create data loaders
    # train_loader, _ = create_dataloader_from_fasta(sample_text, batch_size=8, max_length=512, stride=512)
    # val_loader, tokenizer = create_dataloader_from_fasta(sample_text, batch_size=8, max_length=512, stride=512)


    print(f"Total tokens in training set: {count_tokens_in_dataloader(train_loader)}")
    print(f"Total tokens in validation set: {count_tokens_in_dataloader(val_loader)}")

    print("\n=== Data Quality Check ===")
    for i, (inp, tgt) in enumerate(train_loader):
        if i == 0:
            print(f"Input shape: {inp.shape}")
            print(f"Target shape: {tgt.shape}")
            print(f"Sample input IDs: {inp[0][:20]}")
            print(f"Sample target IDs: {tgt[0][:20]}")
            print(f"Decoded input: {tokenizer.decode(inp[0][:50].tolist())}")

            # Check for data diversity
            unique_tokens = torch.unique(inp)
            print(f"Unique tokens in batch: {unique_tokens}")
            break

    num_epochs = 15
    # Train model
    print("Starting training...")
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs = 15, eval_freq=50, eval_iter=25,
        start_context="ACGTACGT", tokenizer=tokenizer, scheduler=scheduler
    )

    print("Training completed!")
    print(f"Final train loss: {train_losses[-1]:.3f}")
    print(f"Final val loss: {val_losses[-1]:.3f}")