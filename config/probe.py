# config/probe.py
# Config for "Scaling Law Probes"
# Designed to run quickly to determine optimal model size

out_dir = 'out-probe'
eval_interval = 250
eval_iters = 20
log_interval = 10

always_save_checkpoint = False

wandb_log = False # Keep it simple for now

# Fixed constraints for the experiment
dataset = 'dna_sequences'
gradient_accumulation_steps = 8 
batch_size = 4
block_size = 16640 

# Optimization
max_iters = 1000      # STOP exactly here
lr_decay_iters = 1000
dropout = 0.0         # No dropout for probes (we want raw capacity)
learning_rate = 1e-3  # Slightly higher for small models
min_lr = 1e-4

# These will be overridden by command line
n_layer = 2
n_head = 4
n_embd = 128

