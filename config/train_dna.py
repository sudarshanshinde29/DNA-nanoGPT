# config for training GPT-2 on human mtDNA sequences
# launch as: 
# python train.py config/train_dna.py --batch_size=4 --gradient_accumulation_steps=32

out_dir = 'out-dna'
eval_interval = 250
eval_iters = 25
log_interval = 10

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

wandb_log = False # override via command line if you like
wandb_project = 'dna-gpt'
wandb_run_name = 'dna-gpt-rotary'

dataset = 'dna_sequences' # Expected folder name in data/
gradient_accumulation_steps = 32 # simulate larger batch size
batch_size = 4 # small micro-batch size due to large context length (16k)
block_size = 16640 # Padded length of mtDNA (multiple of 128 for efficiency)

# Model config
n_layer = 8
n_head = 8
n_embd = 768
dropout = 0.1

# AdamW optimizer settings
learning_rate = 6e-4
max_iters = 3000  # (555 steps * 5.4 epochs)
lr_decay_iters = 3000
min_lr = 6e-5 
beta2 = 0.95

# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.

# System
device = 'cuda'
compile = True # use PyTorch 2.0 to compile the model to be faster

