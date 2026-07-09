#!/usr/bin/env python3
"""
train.py -- WazobiaVoice LoRA training (AMD droplet / ROCm version)
Run AFTER prepare_data.py has finished (metadata.csv must exist).
    docker exec -it rocm /bin/bash
    cd /workspace/wazobia
    python3 train.py 2>&1 | tee train.log

Safe to re-run: it checks HF for a previous merged model and resumes from it
if found (same behavior as the Kaggle notebook's session-resume cells).

Epoch counting across sessions:
  Resume works by loading the merged model as the new base -- there is no
  persisted epoch counter inside the weights. So "EPOCHS" below is always
  ADDITIONAL epochs for *this* run, not a total. True progress is tracked
  separately in training_state.json on the HF repo and used to label
  checkpoints/logs correctly (e.g. checkpoint_epoch3_step200.pt) even
  though each session's local epoch loop always starts counting at 0.
"""
import os, sys, json, shutil, threading, time, glob, subprocess
import torch
from huggingface_hub import (
    login, HfApi, create_repo,
    upload_file, upload_folder,
    hf_hub_download, list_repo_files,
)

HF_TOKEN = os.environ.get('HF_TOKEN')
if not HF_TOKEN:
    print('ERROR: HF_TOKEN environment variable not set.')
    sys.exit(1)

login(token=HF_TOKEN)
api = HfApi()

OUT_MODEL_ID   = 'Axiveri/WazobiaVoice'
WORKDIR        = os.environ.get('WAZOBIA_WORKDIR', '/workspace/wazobia')
DATA_DIR       = WORKDIR + '/audio_data'
META_CSV       = DATA_DIR + '/metadata.csv'
CKPT_DIR       = WORKDIR + '/checkpoints_lora'
MERGED_DIR     = CKPT_DIR + '/merged_model'
LORA_PY        = WORKDIR + '/ft/lora.py'
FIX_PY         = WORKDIR + '/ft/fix_merged_model.py'
FT_DIR         = WORKDIR + '/ft'

# ---- Single source of truth for this run's epoch count ----
# Change ONLY this number to control how many epochs this session trains.
# It is used both to patch lora.py's EPOCHS and to compute the new running
# total written to training_state.json after a successful merge.
EPOCHS_THIS_RUN = 8

# Used only if training_state.json can't be found on HF but a merged model
# already exists (i.e. the first run after adding this tracking). Update
# this if you know the true epoch count some other way.
EPOCH_OFFSET_FALLBACK = 2

if not os.path.exists(META_CSV):
    print('ERROR:', META_CSV, 'not found -- run prepare_data.py first.')
    sys.exit(1)

create_repo(OUT_MODEL_ID, repo_type='model', token=HF_TOKEN, exist_ok=True, private=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device name:', torch.cuda.get_device_name(0))
print('Device:', DEVICE)

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('HIP_VISIBLE_DEVICES', '0')

# ---- Check HF training history (one listing, reused everywhere below) ----
print('Checking HF for training history...')
try:
    repo_files = list(list_repo_files(OUT_MODEL_ID, repo_type='model', token=HF_TOKEN))
except Exception as e:
    print('HF check failed:', str(e))
    repo_files = []

has_merged = any('merged_model/t3_mtl23ls_v2.safetensors' in f for f in repo_files)

EPOCH_OFFSET = 0
if 'training_state.json' in repo_files:
    try:
        state_dl = hf_hub_download(OUT_MODEL_ID, 'training_state.json', repo_type='model', token=HF_TOKEN)
        with open(state_dl) as f:
            state = json.load(f)
        EPOCH_OFFSET = state.get('total_epochs_completed', EPOCH_OFFSET_FALLBACK)
        print('Found training_state.json -> epochs already completed:', EPOCH_OFFSET)
    except Exception as e:
        print('training_state.json read failed:', str(e)[:80])
        EPOCH_OFFSET = EPOCH_OFFSET_FALLBACK if has_merged else 0
elif has_merged:
    # Merged model predates this tracking system -- use the known fallback
    # rather than silently mislabeling checkpoints as epoch 0-N again.
    EPOCH_OFFSET = EPOCH_OFFSET_FALLBACK
    print('Merged model exists but no training_state.json yet -- using fallback offset:', EPOCH_OFFSET)
else:
    print('No prior training found -- starting fresh, epoch offset 0')

print('Epoch offset for this run:', EPOCH_OFFSET)
print('This run adds', EPOCHS_THIS_RUN, 'epochs ->', EPOCH_OFFSET, '+', EPOCHS_THIS_RUN,
      '=', EPOCH_OFFSET + EPOCHS_THIS_RUN, 'total after this run')

# ---- Patch lora.py (from Cell 4) ----
# Cell 4 — Patch lora.py with our config
# All patch strings confirmed from the official README / source

with open(LORA_PY, 'r', encoding='utf-8') as f:
    src = f.read()

original_src = src  # keep backup

patches = [
    # Paths
    ('AUDIO_DATA_DIR = "./audio_data"',
     'AUDIO_DATA_DIR = "' + DATA_DIR + '"'),

    # Also injects EPOCH_OFFSET as a module-level constant in lora.py so the
    # training loop, checkpoint saves, and logs below can reference it.
    ('CHECKPOINT_DIR = "checkpoints_lora"',
     'CHECKPOINT_DIR = "' + CKPT_DIR + '"\n'
     'EPOCH_OFFSET = ' + str(EPOCH_OFFSET) + '  # epochs completed in prior sessions, injected by train.py'),

    # Epochs THIS RUN adds on top of EPOCH_OFFSET. Single source of truth is
    # EPOCHS_THIS_RUN near the top of train.py -- change it there, not here.
    # The loop still runs range(EPOCHS) iterations; only the *labels*
    # (checkpoint filenames, progress bar, log lines) get offset to show the
    # true epoch count across sessions.
    ('EPOCHS = 50',
     'EPOCHS = ' + str(EPOCHS_THIS_RUN)),

    # Multi-language: read language_id from metadata row
    # README confirmed: change line 1079
    ("language_id='ar'",
     "language_id=row.get('language_id', 'en')"),

    # Audio length: cap at 30s (radio clips are 3-10s, filters outliers)
    ('MAX_AUDIO_LENGTH = 400.0',
     'MAX_AUDIO_LENGTH = 30.0'),

    # Checkpoint filenames must reflect true epoch count across sessions,
    # not just this session's local counter (which always starts at 0).
    ('save_checkpoint(model, lora_layers, optimizer, epoch, global_step, avg_loss, CHECKPOINT_DIR)',
     'save_checkpoint(model, lora_layers, optimizer, EPOCH_OFFSET + epoch, global_step, avg_loss, CHECKPOINT_DIR)'),

    # Tag save_checkpoint with an is_epoch_end flag so the end-of-epoch save
    # gets a distinct filename (_epochend.pt). This lets the checkpoint
    # watcher's cleanup keep every epoch-end checkpoint permanently (small:
    # ~272MB each, only ~8-10 ever exist) while still pruning the frequent
    # intra-epoch step checkpoints. Needed so epochs 8/9/10 can actually be
    # merged and compared afterward instead of being deleted by cleanup.
    ('def save_checkpoint(\n   model: ChatterboxMultilingualTTS,\n   lora_layers: Dict[str, LoRALayer],\n   optimizer: torch.optim.Optimizer,\n   epoch: int,\n   step: int,\n   loss: float,\n   checkpoint_dir: str,\n   is_best: bool = False,\n):\n   """Save training checkpoint"""\n   checkpoint_path = Path(checkpoint_dir) / f"checkpoint_epoch{epoch}_step{step}.pt"',
     'def save_checkpoint(\n   model: ChatterboxMultilingualTTS,\n   lora_layers: Dict[str, LoRALayer],\n   optimizer: torch.optim.Optimizer,\n   epoch: int,\n   step: int,\n   loss: float,\n   checkpoint_dir: str,\n   is_best: bool = False,\n   is_epoch_end: bool = False,\n):\n   """Save training checkpoint"""\n   suffix = "_epochend" if is_epoch_end else ""\n   checkpoint_path = Path(checkpoint_dir) / f"checkpoint_epoch{epoch}_step{step}{suffix}.pt"'),

    ('save_checkpoint(model, lora_layers, optimizer, epoch, global_step, avg_val_loss, CHECKPOINT_DIR)',
     'save_checkpoint(model, lora_layers, optimizer, EPOCH_OFFSET + epoch, global_step, avg_val_loss, CHECKPOINT_DIR, is_epoch_end=True)'),

    # Progress bar and log line: show true epoch number/total, not just this
    # session's local counter.
    ('desc=f"Epoch {epoch+1}/{EPOCHS}"',
     'desc=f"Epoch {EPOCH_OFFSET+epoch+1}/{EPOCH_OFFSET+EPOCHS}"'),

    ('print(f"Epoch {epoch+1} - Train Loss: {train_loss/train_steps:.4f}, Val Loss: {avg_val_loss:.4f}")',
     'print(f"Epoch {EPOCH_OFFSET+epoch+1} - Train Loss: {train_loss/train_steps:.4f}, Val Loss: {avg_val_loss:.4f}")'),
]

applied = 0
for old, new in patches:
    if old in src:
        src = src.replace(old, new, 1)
        applied += 1
        print('Patched:', old[:50], '->', new[:50])
    else:
        print('WARN — not found:', old[:50])

with open(LORA_PY, 'w', encoding='utf-8') as f:
    f.write(src)

print()
print('Patches applied:', applied, '/', len(patches))

# Also patch fix_merged_model.py to use our checkpoint dir
with open(FIX_PY, 'r', encoding='utf-8') as f:
    fix_src = f.read()
if 'checkpoints_lora' in fix_src:
    fix_src = fix_src.replace('checkpoints_lora', CKPT_DIR)
    with open(FIX_PY, 'w', encoding='utf-8') as f:
        f.write(fix_src)
    print('fix_merged_model.py patched.')
else:
    print('fix_merged_model.py — path already correct or uses variable.')

# ---- Resume check (from Cell 5) ----
# Cell 5 — Session resume: use previous merged model if found
# (repo_files / has_merged were already computed above)
# If found: download it + patch lora.py to load from_local (not from_pretrained)
# This is the confirmed resume method from the README (line 741)

RESUME_FROM_LOCAL = False

if has_merged:
    print('Found merged model on HF — downloading...')
    os.makedirs(MERGED_DIR, exist_ok=True)

    # Files that must exist in merged_model/ for from_local() to work
    model_files = [
        't3_mtl23ls_v2.safetensors',
        's3gen.pt',
        've.pt',
        'conds.pt',
        'grapheme_mtl_merged_expanded_v1.json',
    ]
    for fname in model_files:
        hf_path = 'merged_model/' + fname
        if hf_path in repo_files:
            try:
                dl = hf_hub_download(
                    OUT_MODEL_ID, hf_path,
                    repo_type='model', token=HF_TOKEN,
                )
                shutil.copy(dl, MERGED_DIR + '/' + fname)
                print('  OK', fname)
            except Exception as e:
                print('  FAIL', fname, str(e)[:60])

    # Patch lora.py: replace from_pretrained with from_local (README line 741)
    with open(LORA_PY, 'r') as f:
        src = f.read()

    old_load = 'ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)'
    new_load  = 'ChatterboxMultilingualTTS.from_local("' + MERGED_DIR + '", device=DEVICE)'

    if old_load in src:
        # NOTE: count is intentionally unlimited (not the usual `,1`). lora.py
        # calls ChatterboxMultilingualTTS.from_pretrained(device=DEVICE) TWICE
        # -- once to load the training base, again at the end to build the
        # model that gets the final LoRA merge baked into it. Patching only
        # the first occurrence left the final merge silently starting from
        # the ORIGINAL pretrained model instead of the resumed one, discarding
        # all prior epochs' progress at merge time with no error or warning.
        occurrences = src.count(old_load)
        src = src.replace(old_load, new_load)
        with open(LORA_PY, 'w') as f:
            f.write(src)
        RESUME_FROM_LOCAL = True
        print('lora.py patched to resume from merged model (' + str(occurrences) + ' call site(s) updated).')
    else:
        print('WARN: from_pretrained line not found — may already be patched.')
        RESUME_FROM_LOCAL = True
else:
    print('No previous merged model — fresh training start.')

print('Resume from local:', RESUME_FROM_LOCAL)

# ---- Checkpoint watcher (from Cell 6) ----
# Cell 6 — Background checkpoint watcher
# Pushes every new .pt file in CKPT_DIR to HF as it appears.
# Keeps only the LATEST per-step checkpoint (local + HF) so the repo doesn't
# bloat over long runs, while still leaving one file available to resume
# from if this session crashes mid-run. best_model.pt and
# final_lora_adapter.pt are left alone -- they're deliberately-kept files,
# not part of the rolling per-step sequence.
STOP_WATCHER = threading.Event()
pushed_files = set()
last_pushed_ckpt = {'local': None, 'remote': None}

def checkpoint_watcher():
    print('Watcher started — monitoring:', CKPT_DIR)
    while not STOP_WATCHER.is_set():
        try:
            for ck in sorted(glob.glob(CKPT_DIR + '/*.pt'), key=os.path.getmtime):
                if ck in pushed_files:
                    continue
                basename = os.path.basename(ck)
                remote_path = 'checkpoints/' + basename
                try:
                    upload_file(
                        path_or_fileobj=ck,
                        path_in_repo=remote_path,
                        repo_id=OUT_MODEL_ID,
                        repo_type='model',
                        token=HF_TOKEN,
                    )
                    pushed_files.add(ck)
                    print('  Pushed:', basename)
                except Exception as e:
                    print('  Push fail:', basename, str(e)[:50])
                    continue

                # Rolling cleanup: only for intra-epoch step checkpoints.
                # Epoch-end checkpoints (_epochend.pt) are kept permanently --
                # they're what per-epoch merge/comparison needs later, and
                # there are only ever a handful of them (~272MB each).
                if basename.startswith('checkpoint_epoch') and not basename.endswith('_epochend.pt'):
                    prev_local = last_pushed_ckpt['local']
                    prev_remote = last_pushed_ckpt['remote']

                    if prev_local and prev_local != ck and os.path.exists(prev_local):
                        try:
                            os.remove(prev_local)
                            print('  Removed old local checkpoint:', os.path.basename(prev_local))
                        except Exception as e:
                            print('  Local cleanup fail:', str(e)[:50])

                    if prev_remote and prev_remote != remote_path:
                        try:
                            api.delete_file(
                                path_in_repo=prev_remote,
                                repo_id=OUT_MODEL_ID,
                                repo_type='model',
                                token=HF_TOKEN,
                            )
                            print('  Removed old HF checkpoint:', prev_remote)
                        except Exception as e:
                            print('  HF cleanup fail:', str(e)[:50])

                    last_pushed_ckpt['local'] = ck
                    last_pushed_ckpt['remote'] = remote_path
        except Exception:
            pass
        time.sleep(90)

watcher = threading.Thread(target=checkpoint_watcher, daemon=True)
watcher.start()
print('Watcher thread running.')

# ---- Run training (from Cell 7) ----
# Cell 7 — Run lora.py with live log streaming
# Runs on GPU 0 only (16GB T4 — sufficient for batch=1 LoRA r=32)
# GPU 1 available for overflow
# Output streams line-by-line so you see loss + step progress in real time

print('Starting lora.py ...')
print('Data dir:', DATA_DIR)
print('Checkpoint dir:', CKPT_DIR)
print('Resume from local:', RESUME_FROM_LOCAL)
print('Epoch offset:', EPOCH_OFFSET, '| This run:', EPOCHS_THIS_RUN, 'epochs')
print()

env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'HIP_VISIBLE_DEVICES': '0'}

proc = subprocess.Popen(
    [sys.executable, LORA_PY],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    cwd=FT_DIR,
    env=env,
)

try:
    for line in proc.stdout:
        print(line, end='', flush=True)
    proc.wait()
    print()
    print('lora.py finished. Exit code:', proc.returncode)
except KeyboardInterrupt:
    proc.terminate()
    print('Training interrupted. Checkpoints already pushed to HF by watcher.')

STOP_WATCHER.set()
print('Watcher stopped.')

# ---- Fix + push merged model (from Cell 8) ----
# Cell 8 — Run fix_merged_model.py + push merged model to HF
# fix_merged_model.py converts t3_mtl23ls_v2.pt -> t3_mtl23ls_v2.safetensors
# This is required for from_local() to work in the next session

print('Running fix_merged_model.py ...')
result = subprocess.run(
    [sys.executable, FIX_PY],
    capture_output=True, text=True,
    cwd=FT_DIR,
)
print(result.stdout)
if result.returncode != 0:
    print('STDERR:', result.stderr[:500])
    print()
    print('fix_merged_model.py failed — this usually means training did not')
    print('complete a full epoch. Checkpoint .pt files are still on HF.')
else:
    print('Merged model ready at:', MERGED_DIR)

# Verify expected output files
expected = [
    't3_mtl23ls_v2.safetensors',
    't3_mtl23ls_v2.pt',
    's3gen.pt',
    've.pt',
    'conds.pt',
    'grapheme_mtl_merged_expanded_v1.json',
]
print()
print('Merged model files:')
all_present = True
for fname in expected:
    fpath = MERGED_DIR + '/' + fname
    if os.path.exists(fpath):
        print('  OK  ', fname, round(os.path.getsize(fpath)/1e6, 1), 'MB')
    else:
        print('  MISS', fname)
        all_present = False

if all_present:
    # Write voice persona config (shipped with model)
    personas = {
        'wura'   : {'language_id': 'yo', 'gender': 'female', 'region': 'Lagos',
                    'exaggeration': 0.60, 'cfg_weight': 0.50, 'temperature': 0.70,
                    'description': 'Warm Yoruba female voice, Lagos',
                    'best_for': ['education', 'customer_service', 'audiobooks']},
        'bolaji' : {'language_id': 'yo', 'gender': 'male', 'region': 'Ibadan',
                    'exaggeration': 0.42, 'cfg_weight': 0.62, 'temperature': 0.50,
                    'description': 'Deep authoritative Yoruba male, Ibadan',
                    'best_for': ['news', 'corporate', 'documentaries']},
        'ife'    : {'language_id': 'yo', 'gender': 'female', 'region': 'Lagos',
                    'exaggeration': 0.72, 'cfg_weight': 0.38, 'temperature': 0.95,
                    'description': 'Young energetic Yoruba female, Lagos',
                    'best_for': ['social_media', 'ads', 'entertainment']},
        'musa'   : {'language_id': 'ha', 'gender': 'male', 'region': 'Kano',
                    'exaggeration': 0.40, 'cfg_weight': 0.65, 'temperature': 0.48,
                    'description': 'Deep commanding Hausa male, Kano',
                    'best_for': ['radio', 'news', 'announcements']},
        'hauwa'  : {'language_id': 'ha', 'gender': 'female', 'region': 'Kaduna',
                    'exaggeration': 0.55, 'cfg_weight': 0.50, 'temperature': 0.68,
                    'description': 'Warm conversational Hausa female, Kaduna',
                    'best_for': ['health', 'community', 'e-learning']},
        'emeka'  : {'language_id': 'ig', 'gender': 'male', 'region': 'Enugu',
                    'exaggeration': 0.44, 'cfg_weight': 0.58, 'temperature': 0.52,
                    'description': 'Precise professional Igbo male, Enugu',
                    'best_for': ['corporate', 'fintech', 'legal']},
        'adaeze' : {'language_id': 'ig', 'gender': 'female', 'region': 'Imo',
                    'exaggeration': 0.68, 'cfg_weight': 0.44, 'temperature': 0.82,
                    'description': 'Elegant storyteller Igbo female, Imo',
                    'best_for': ['storytelling', 'audiobooks', 'education']},
        'tunde'  : {'language_id': 'pcm', 'gender': 'male', 'region': 'Lagos',
                    'exaggeration': 0.82, 'cfg_weight': 0.32, 'temperature': 1.00,
                    'description': 'Street Lagos Pidgin male, high energy',
                    'best_for': ['social_media', 'comedy', 'casual_ads']},
        'ngozi'  : {'language_id': 'pcm', 'gender': 'female', 'region': 'Port Harcourt',
                    'exaggeration': 0.68, 'cfg_weight': 0.44, 'temperature': 0.80,
                    'description': 'Warm no-nonsense Pidgin female, Port Harcourt',
                    'best_for': ['community', 'radio', 'local_ads']},
        'james'  : {'language_id': 'en', 'gender': 'male', 'region': 'Lagos Island',
                    'exaggeration': 0.48, 'cfg_weight': 0.57, 'temperature': 0.55,
                    'description': 'Professional Nigerian English male, Lagos Island',
                    'best_for': ['tech', 'fintech', 'corporate', 'voice_assistants']},
    }

    config_path = MERGED_DIR + '/voices_config.json'
    with open(config_path, 'w') as f:
        json.dump(personas, f, indent=2)
    print('Voice persona config written.')

    # Push merged model to HF
    print()
    print('Pushing merged model to HF...')
    upload_folder(
        folder_path=MERGED_DIR,
        path_in_repo='merged_model',
        repo_id=OUT_MODEL_ID,
        repo_type='model',
        token=HF_TOKEN,
    )
    print('Pushed -> https://huggingface.co/' + OUT_MODEL_ID)

    # Push updated training_state.json so the NEXT session knows the true
    # total epoch count (this is what makes checkpoint labeling and the
    # progress bar correct across sessions, without relying on a fragile
    # hardcoded fallback every time).
    new_total = EPOCH_OFFSET + EPOCHS_THIS_RUN
    state_path = os.path.join(WORKDIR, 'training_state.json')
    with open(state_path, 'w') as f:
        json.dump({'total_epochs_completed': new_total}, f, indent=2)
    upload_file(
        path_or_fileobj=state_path,
        path_in_repo='training_state.json',
        repo_id=OUT_MODEL_ID,
        repo_type='model',
        token=HF_TOKEN,
    )
    print('training_state.json updated -> total_epochs_completed =', new_total)
else:
    print()
    print('Merged model incomplete — run Cell 9 anyway to test with checkpoints.')
