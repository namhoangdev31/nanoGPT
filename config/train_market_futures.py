# Config for training nanoX on Crypto Futures market sequences
# Uses data/market (generated via python data/market/prepare.py)

out_dir = 'out-market-futures'
eval_interval = 250
eval_iters = 100
log_interval = 10

always_save_checkpoint = True

wandb_log = False
wandb_project = 'nanoX-market'
wandb_run_name = 'crypto-futures-v1'

dataset = 'market'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

# Model Architecture (Efficient ~10.6M parameter Transformer)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.1
bias = False

# Optimizer
learning_rate = 1e-3
max_iters = 3000
lr_decay_iters = 3000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100
