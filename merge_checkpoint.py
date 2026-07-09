#!/usr/bin/env python3
"""
merge_checkpoint.py -- Correctly merge a single LoRA training checkpoint
into a full model, for testing/comparing individual epochs (e.g. 8 vs 9 vs 10).

WHY THIS EXISTS:
lora.py's own end-of-run merge is broken for resumed sessions. It calls
ChatterboxMultilingualTTS.from_pretrained(device=DEVICE) to build the model
it merges the final LoRA weights into -- the ORIGINAL base, not whatever
merged_model you resumed from. So on any session after the first, its
automatic merged_model/ silently discards all prior epochs' progress.
This script merges onto the correct base explicitly, every time.

USAGE:
    cd /workspace/wazobia
    python3 merge_checkpoint.py \\
        --checkpoint checkpoints_lora/checkpoint_epoch9_step25000_epochend.pt \\
        --base-dir checkpoints_lora/merged_model_epoch2 \\
        --out checkpoints_lora/merged_model_epoch9

    # For the very first training session (no prior merged model to resume
    # from), use --base-dir pretrained instead of a path:
    python3 merge_checkpoint.py \\
        --checkpoint checkpoints_lora/checkpoint_epoch1_step6800_epochend.pt \\
        --base-dir pretrained \\
        --out checkpoints_lora/merged_model_epoch1

Only checkpoints saved with is_epoch_end=True (filenames ending
"_epochend.pt") represent a clean end-of-epoch state -- use those, not the
intra-epoch step checkpoints.

--base-dir must be the merged model this checkpoint's LoRA weights were
TRAINED ON TOP OF. If your training_state.json said EPOCH_OFFSET=2 when this
checkpoint's session started, --base-dir is the epoch-2 merged model
(download it from HF first if it's not already local), NOT epoch 8/9/10 --
each epoch's checkpoint is a delta on top of the SAME frozen starting base
used for that whole session, not a delta on top of the previous epoch.
"""
import argparse, os, sys, shutil
import torch

WORKDIR = os.environ.get('WAZOBIA_WORKDIR', '/workspace/wazobia')
FT_DIR = WORKDIR + '/ft'
sys.path.insert(0, FT_DIR)

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True, help='Path to a checkpoint_epoch*_step*_epochend.pt file')
parser.add_argument('--base-dir', required=True, help='Path to the merged model this checkpoint trained on top of, or "pretrained" for the original base')
parser.add_argument('--out', required=True, help='Output directory for the merged model')
args = parser.parse_args()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', DEVICE)

if not os.path.exists(args.checkpoint):
    print('ERROR: checkpoint not found:', args.checkpoint)
    sys.exit(1)

if not os.path.basename(args.checkpoint).endswith('_epochend.pt'):
    print('WARNING: this does not look like an epoch-end checkpoint.')
    print('Intra-epoch step checkpoints are mid-epoch snapshots -- results')
    print('may be inconsistent with what you expect from "epoch N".')

# Import lora.py's own model classes / LoRA machinery rather than
# reimplementing the merge math -- avoids drift if lora.py's LoRA config
# ever changes. Importing does NOT run training (guarded by
# `if __name__ == "__main__"` in lora.py), it only executes top-level
# constants, imports, and class/function definitions.
from lora import (
    ChatterboxMultilingualTTS, inject_lora_layers, merge_lora_weights,
    LORA_RANK, LORA_ALPHA, LORA_DROPOUT,
)
from huggingface_hub import hf_hub_download

target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

print('Loading base model...')
if args.base_dir == 'pretrained':
    model = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
else:
    if not os.path.isdir(args.base_dir):
        print('ERROR: base-dir not found:', args.base_dir)
        print('Download the base merged model from HF first if needed.')
        sys.exit(1)
    model = ChatterboxMultilingualTTS.from_local(args.base_dir, device=DEVICE)
print('Base model loaded from:', args.base_dir)

print('Loading checkpoint:', args.checkpoint)
checkpoint = torch.load(args.checkpoint, map_location=DEVICE)
print('  Checkpoint epoch:', checkpoint.get('epoch'), '| step:', checkpoint.get('step'), '| loss:', checkpoint.get('loss'))

lora_state = checkpoint['lora_state_dict']

# lora_state_dict has flat keys like "<module.name>.lora_A" / "<module.name>.lora_B".
# Injecting fresh LoRALayer objects at the same target modules/rank/alpha/
# dropout used during training, then loading these saved tensors into them,
# reconstructs exactly what training had at that point.
print('Injecting LoRA layers (rank=' + str(LORA_RANK) + ', alpha=' + str(LORA_ALPHA) + ')...')
lora_layers = inject_lora_layers(
    model.t3.tfmr, target_modules,
    rank=LORA_RANK, alpha=LORA_ALPHA, dropout=LORA_DROPOUT,
)

loaded, missing = 0, []
for name, layer in lora_layers.items():
    key_a, key_b = name + '.lora_A', name + '.lora_B'
    if key_a in lora_state and key_b in lora_state:
        layer.lora_A.data = lora_state[key_a].to(DEVICE)
        layer.lora_B.data = lora_state[key_b].to(DEVICE)
        loaded += 1
    else:
        missing.append(name)

print('Loaded LoRA weights for', loaded, '/', len(lora_layers), 'layers')
if missing:
    print('WARNING: no saved weights found for:', missing[:5], '...' if len(missing) > 5 else '')

print('Merging LoRA weights into base model...')
model = merge_lora_weights(model, lora_layers)

os.makedirs(args.out, exist_ok=True)
print('Saving merged model to:', args.out)
torch.save(model.ve.state_dict(), os.path.join(args.out, 've.pt'))
torch.save(model.t3.state_dict(), os.path.join(args.out, 't3_mtl23ls_v2.pt'))
torch.save(model.s3gen.state_dict(), os.path.join(args.out, 's3gen.pt'))

tokenizer_path = hf_hub_download(repo_id='ResembleAI/chatterbox', filename='grapheme_mtl_merged_expanded_v1.json')
shutil.copy(tokenizer_path, os.path.join(args.out, 'grapheme_mtl_merged_expanded_v1.json'))

if getattr(model, 'conds', None):
    model.conds.save(os.path.join(args.out, 'conds.pt'))
    print('  Saved conds.pt')
else:
    print('  No conds on base model -- skipped conds.pt (inherit from base dir if needed)')

# Convert to safetensors (same as fix_merged_model.py) so from_local() works.
from safetensors.torch import save_file
t3_state = torch.load(os.path.join(args.out, 't3_mtl23ls_v2.pt'), map_location='cpu')
save_file(t3_state, os.path.join(args.out, 't3_mtl23ls_v2.safetensors'))
print('  Converted t3 to safetensors')

print()
print('Done. Test this epoch with:')
print(f"  model = ChatterboxMultilingualTTS.from_local('{args.out}', device='{DEVICE}')")
