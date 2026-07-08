#!/usr/bin/env python3
"""
prepare_data.py — WazobiaVoice dataset pull + metadata.csv builder (AMD droplet version)
Adapted from the Kaggle notebook. Run this first, inside the `rocm` container:
    docker exec -it rocm /bin/bash
    cd /workspace/wazobia
    python3 prepare_data.py 2>&1 | tee prepare_data.log

Resumable: if metadata.csv already exists, this script exits immediately
(matching the notebook's session-resume behavior). Delete metadata.csv to force
a full re-pull.
"""
import os, sys, json, shutil
from datasets import load_dataset, Audio as DsAudio
from huggingface_hub import login, HfApi, create_repo

HF_TOKEN = os.environ.get('HF_TOKEN')
if not HF_TOKEN:
    print('ERROR: HF_TOKEN environment variable not set.')
    print('Run: export HF_TOKEN="hf_your_token_here"  (and add to ~/.bashrc)')
    sys.exit(1)

login(token=HF_TOKEN)
api = HfApi()

OUT_MODEL_ID   = 'Axiveri/WazobiaVoice'
SRC_DATASET_ID = 'Axiveri/wazobia-tts-cc'

WORKDIR        = os.environ.get('WAZOBIA_WORKDIR', '/workspace/wazobia')
DATA_DIR       = WORKDIR + '/audio_data'
AUDIO_DIR      = DATA_DIR + '/audio'
META_CSV       = DATA_DIR + '/metadata.csv'
CKPT_DIR       = WORKDIR + '/checkpoints_lora'
MERGED_DIR     = CKPT_DIR + '/merged_model'
LORA_PY        = WORKDIR + '/ft/lora.py'
FIX_PY         = WORKDIR + '/ft/fix_merged_model.py'

MAX_CLIPS_PER_LANG = 8000
WAZOBIA_EN_CAP      = 300
TARGET_SR          = 24_000

for d in (AUDIO_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)

create_repo(OUT_MODEL_ID, repo_type='model', token=HF_TOKEN, exist_ok=True, private=True)
print('Private model repo ready ->', OUT_MODEL_ID)

# Cell 3 — Pull all datasets + build metadata.csv
# Skips if metadata.csv already exists (session resume)

if os.path.exists(META_CSV):
    print('metadata.csv exists — skipping dataset pull.')
else:
    import csv, io, soundfile as sf, librosa
    import torchaudio
    from datasets import load_dataset
    from datasets import Audio as DsAudio

    # Force soundfile backend — bypasses torchcodec / libtorchcodec errors
    try:
        torchaudio.set_audio_backend('soundfile')
    except Exception:
        pass

    rows   = []
    errors = 0
    lang_counts = {'yo': 0, 'ha': 0, 'ig': 0, 'pcm': 0, 'en': 0}

    def decode_audio_field(af):
        # Handles decoded array, raw bytes, or file path
        if isinstance(af, dict):
            if 'array' in af and af['array'] is not None:
                return np.array(af['array'], dtype=np.float32), int(af['sampling_rate'])
            elif 'bytes' in af and af['bytes']:
                return sf.read(io.BytesIO(af['bytes']), dtype='float32', always_2d=False)
            elif 'path' in af and af['path']:
                return sf.read(af['path'], dtype='float32', always_2d=False)
        elif isinstance(af, str):
            return sf.read(af, dtype='float32', always_2d=False)
        raise ValueError('Unknown audio field type: ' + str(type(af)))

    def export_clip(audio_field, text, lang, label):
        global errors
        if lang_counts.get(lang, 0) >= MAX_CLIPS_PER_LANG:
            return False
        try:
            arr, sr = decode_audio_field(audio_field)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != TARGET_SR:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
            dur = len(arr) / TARGET_SR
            if dur < 1.0 or dur > 30.0:
                return False
            idx   = sum(lang_counts.values())
            fname = label + '_' + str(idx).zfill(6) + '.wav'
            sf.write(AUDIO_DIR + '/' + fname, arr, TARGET_SR)
            rows.append({
                'file_name'       : 'audio/' + fname,
                'transcription'   : text.strip(),
                'duration_seconds': round(dur, 3),
                'language_id'     : lang,
            })
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            return True
        except Exception:
            errors += 1
            return False

    def load_and_export(ds_name, ds_kwargs, lang, label, text_key='text', max_stream=15000):
        if lang_counts.get(lang, 0) >= MAX_CLIPS_PER_LANG:
            print('[' + label + '] lang cap reached, skip')
            return
        print('Loading', label, '...')
        try:
            ds = load_dataset(ds_name, **ds_kwargs)
            # Cast audio to raw bytes — bypasses torchcodec/libtorchcodec
            try:
                ds = ds.cast_column('audio', DsAudio(decode=False))
            except Exception:
                pass
            added = 0
            for i, r in enumerate(ds):
                if i >= max_stream: break
                if lang_counts.get(lang, 0) >= MAX_CLIPS_PER_LANG: break
                if i > 0 and i % 1000 == 0:
                    print('  ...' + label + ' scanned', i, 'rows, added:', added)
                text = (r.get(text_key) or r.get('sentence') or
                        r.get('transcript') or r.get('transcription') or '').strip()
                if not text: continue
                af = r.get('audio') or r.get('path')
                if af is None: continue
                if export_clip(af, text, lang, label):
                    added += 1
            print('[' + label + '] added:', added)
        except Exception as e:
            print('[' + label + '] FAILED:', str(e)[:120])

    # ── 1. Axiveri/wazobia-tts-cc ─────────────────────────────────────
    # NOTE: this dataset's 'en' rows are single-speaker (Pastor Kumuyi sermons).
    # We cap 'en' from this source at WAZOBIA_EN_CAP so it doesn't dominate the
    # English slot — real English diversity comes from OpenSLR SLR70 below (source 9).
    print('--- Loading wazobia-tts-cc ---')
    try:
        # streaming=True: this dataset was previously loaded non-streaming, which
        # silently downloads and disk-caches the ENTIRE dataset (all audio bytes)
        # under ~/.cache/huggingface before we ever get a single row. That cache is
        # never cleaned up and was a big chunk of the "no space left on device" crash.
        ds_w = load_dataset(SRC_DATASET_ID, split='train', streaming=True, token=HF_TOKEN)
        try:
            ds_w = ds_w.cast_column('audio', DsAudio(decode=False))
        except Exception:
            pass
        # NOTE: we do NOT call .filter() here. HF's .filter(fn) materializes every
        # column of every row it examines to build the predicate's input dict —
        # including decoding the whole audio column — even though the predicate
        # only needs 'dropped'/'text'. On ~26K rows that silently decoded/resampled
        # every single clip single-threaded with zero progress output, which is what
        # burned 11+ hours with nothing printed after this line. Folding the same
        # check into the loop below skips that entire redundant full-dataset pass.
        wazobia_en_added = 0
        total = 0
        for r in ds_w:
            total += 1
            if total % 500 == 0:
                print('  ...wazobia scanned', total, 'rows, exported so far:', lang_counts)
            if r.get('dropped', False):
                continue
            text = (r.get('text') or '').strip()
            if not text:
                continue
            lang = r.get('lang', 'en')
            if lang not in lang_counts: lang = 'en'
            if lang == 'en' and wazobia_en_added >= WAZOBIA_EN_CAP:
                continue
            if export_clip(r.get('audio'), text, lang, 'wazobia'):
                if lang == 'en':
                    wazobia_en_added += 1
        print('[wazobia] done. Totals:', lang_counts, '| en from wazobia:', wazobia_en_added)
    except Exception as e:
        print('[wazobia] FAILED:', str(e)[:120])

    # ── 2. BibleTTS Hausa (86h, CC-BY-SA) ────────────────────────────
    load_and_export('vpetukhov/bible_tts_hausa',
        {'split': 'train', 'streaming': True}, 'ha', 'bibletts_ha')

    # ── 3. BibleTTS Yoruba (33h, CC-BY-SA) ───────────────────────────
    # No working HF mirror exists for Yoruba BibleTTS (unlike Hausa above).
    # Pull directly from the official OpenSLR SLR129 archive instead of guessing repo IDs.
    def load_bibletts_openslr_yoruba():
        import tarfile, urllib.request, glob as _glob
        label = 'bibletts_yo'
        if lang_counts.get('yo', 0) >= MAX_CLIPS_PER_LANG:
            print('[' + label + '] lang cap reached, skip')
            return
        print('Loading', label, '(direct OpenSLR SLR129 download) ...')
        import shutil as _shutil0
        free_gb = _shutil0.disk_usage(WORKDIR).free // (1024**3)
        if free_gb < 8:
            print('[' + label + '] SKIPPED — only', free_gb, 'GB free, need ~8GB headroom for download+extract')
            return
        url = 'https://openslr.trmal.net/resources/129/yoruba.tgz'
        tgz_path = WORKDIR + '/yoruba_bibletts.tgz'
        extract_dir = WORKDIR + '/bibletts_yoruba'
        try:
            if not os.path.exists(tgz_path):
                print('  [' + label + '] downloading yoruba.tgz (~6.3GB) ...')
                last_pct = [-10]
                def _report(block_num, block_size, total_size):
                    if total_size <= 0:
                        return
                    pct = int(block_num * block_size * 100 / total_size)
                    if pct >= last_pct[0] + 10:
                        last_pct[0] = pct
                        print('    ...download', pct, '%')
                urllib.request.urlretrieve(url, tgz_path, reporthook=_report)
                print('  [' + label + '] download complete:',
                      os.path.getsize(tgz_path) // (1024*1024), 'MB')
            else:
                print('  [' + label + '] tgz already downloaded, skipping fetch')

            if not os.path.exists(extract_dir):
                print('  [' + label + '] extracting archive ...')
                os.makedirs(extract_dir, exist_ok=True)
                with tarfile.open(tgz_path) as tf:
                    tf.extractall(extract_dir)
                print('  [' + label + '] extraction complete')
            else:
                print('  [' + label + '] already extracted, skipping')

            # Only use the train split; files are grouped into subdirectories by book.
            flac_files = [
                p for p in _glob.glob(extract_dir + '/**/*.flac', recursive=True)
                if '/train/' in p.replace('\\', '/')
            ]
            if not flac_files:
                # Fall back: some archives don't nest under a top 'train' dir name explicitly
                flac_files = _glob.glob(extract_dir + '/**/*.flac', recursive=True)
            print('  [' + label + '] found', len(flac_files), 'flac files, exporting ...')

            added = 0
            for i, flac_path in enumerate(flac_files):
                if i > 0 and i % 1000 == 0:
                    print('    ...' + label + ' scanned', i, 'files, added:', added)
                if lang_counts.get('yo', 0) >= MAX_CLIPS_PER_LANG:
                    break
                txt_path = flac_path.rsplit('.', 1)[0] + '.txt'
                if not os.path.exists(txt_path):
                    continue
                with open(txt_path, encoding='utf-8') as tf:
                    text = tf.read().strip()
                if not text:
                    continue
                if export_clip(flac_path, text, 'yo', label):
                    added += 1
            print('[' + label + '] added:', added)
        except Exception as e:
            print('[' + label + '] FAILED:', str(e)[:200])
        finally:
            # Free disk: the raw 6GB tgz + extracted flacs are only needed transiently.
            import shutil as _shutil
            if os.path.exists(tgz_path):
                os.remove(tgz_path)
            if os.path.exists(extract_dir):
                _shutil.rmtree(extract_dir, ignore_errors=True)
            print('  [' + label + '] cleaned up raw download (' +
                  str(_shutil.disk_usage(WORKDIR).free // (1024**3)) + ' GB free)')

    load_bibletts_openslr_yoruba()

    # NOTE: BibleTTS (OpenSLR SLR129) does not include Igbo at all — the aligned
    # languages are only Hausa, Yoruba, Ewe, Akuapem Twi, Asante Twi, and Lingala.
    # There is no BibleTTS Igbo source to add here.

    # ── 4. IroyinSpeech Yoruba (42h, 80 speakers, CC-BY-4.0) ─────────
    load_and_export('Tundragoon/IroyinSpeech',
        {'split': 'train', 'streaming': True}, 'yo', 'iroyin')

    # ── 5. WaxalNLP TTS (yo/ha/ig/pcm, CC-BY-SA) ─────────────────────
    for cfg, lang in [('yor_tts','yo'),('hau_tts','ha'),('ibo_tts','ig'),('pcm_tts','pcm')]:
        load_and_export('google/WaxalNLP',
            {'name': cfg, 'split': 'train', 'streaming': True},
            lang, 'waxal_' + lang)

    # ── 6. FLEURS (yo/ha/ig, CC-BY-4.0) ──────────────────────────────
    for cfg, lang in [('yo_ng','yo'),('ha_ng','ha'),('ig_ng','ig')]:
        load_and_export('google/fleurs',
            {'name': cfg, 'split': 'train', 'streaming': True},
            lang, 'fleurs_' + lang, text_key='transcription')

    # ── 7. Mozilla Common Voice 17 (CC0) ──────────────────────────────
    # trust_remote_code no longer needed/supported in datasets 5.0
    for cfg, lang in [('yo','yo'),('ha','ha'),('ig','ig')]:
        try:
            ds_cv = load_dataset(
                'mozilla-foundation/common_voice_17_0', cfg,
                split='train', streaming=True, token=HF_TOKEN,
            )
            try:
                ds_cv = ds_cv.cast_column('audio', DsAudio(decode=False))
            except Exception:
                pass
            ds_cv = ds_cv.filter(lambda r: int(r.get('up_votes', 0)) >= 2)
            added = 0
            for r in ds_cv:
                if lang_counts.get(lang, 0) >= MAX_CLIPS_PER_LANG: break
                text = r.get('sentence', '').strip()
                if text and export_clip(r.get('audio'), text, lang, 'cv_' + lang):
                    added += 1
            print('[cv_' + lang + '] added:', added)
        except Exception as e:
            print('[cv_' + lang + '] FAILED:', str(e)[:120])

    # ── 8. Nigerian Pidgin ASR (MIT) ───────────────────────────────────
    load_and_export('asr-nigerian-pidgin/nigerian-pidgin-1.0',
        {'split': 'train', 'streaming': True}, 'pcm', 'pidgin_asr')

    # ── 9. OpenSLR SLR70 — real Nigerian-accented English (CC-BY-SA 4.0) ──────
    # Google's crowdsourced Nigerian English corpus: real male + female volunteers
    # recorded in Lagos and London. Commercial-friendly license, plain zip+tsv,
    # no legacy dataset-loading-script problems (unlike AfriSpeech, which is also
    # CC-BY-NC-SA — non-commercial — so it's dropped entirely, not just unreliable).
    # This replaces sole reliance on wazobia's single-speaker (Pastor Kumuyi) 'en' data.
    def load_slr70_nigerian_english():
        import zipfile, urllib.request, glob as _glob
        label = 'slr70_en_ng'
        if lang_counts.get('en', 0) >= MAX_CLIPS_PER_LANG:
            print('[' + label + '] lang cap reached, skip')
            return
        print('Loading', label, '(direct OpenSLR SLR70 download) ...')
        base = 'https://openslr.trmal.net/resources/70/'
        work_dir = WORKDIR + '/slr70_en_ng'
        os.makedirs(work_dir, exist_ok=True)
        added = 0
        for sex in ('female', 'male'):
            # Each sex now gets its OWN try/except — a corrupt/truncated zip on
            # one sex can no longer silently kill the other. This was the root
            # cause of the "zero SLR70 clips" bug: one shared try/except around
            # both sexes meant a raise on 'female' skipped 'male' too.
            try:
                print('  [' + label + '] --- ' + sex + ' ---')
                import shutil as _shutil0
                free_gb = _shutil0.disk_usage(WORKDIR).free // (1024**3)
                if free_gb < 3:
                    print('    [' + label + '] SKIPPED ' + sex + ' — only', free_gb, 'GB free, need ~3GB headroom')
                    continue
                tsv_path = work_dir + '/line_index_' + sex + '.tsv'
                zip_path = work_dir + '/en_ng_' + sex + '.zip'
                extract_dir = work_dir + '/' + sex

                if not os.path.exists(tsv_path):
                    urllib.request.urlretrieve(base + 'line_index_' + sex + '.tsv', tsv_path)

                # Integrity check BEFORE trusting an existing zip: a file that
                # exists but fails zipfile.is_zipfile() is a partial/corrupt
                # download left from a killed run — delete and re-fetch instead
                # of assuming "exists = complete".
                if os.path.exists(zip_path) and not zipfile.is_zipfile(zip_path):
                    print('    existing zip is corrupt/truncated, deleting and re-downloading')
                    os.remove(zip_path)

                if not os.path.exists(zip_path):
                    print('    downloading en_ng_' + sex + '.zip ...')
                    last_pct = [-10]
                    def _report(block_num, block_size, total_size, _last=last_pct):
                        if total_size <= 0:
                            return
                        pct = int(block_num * block_size * 100 / total_size)
                        if pct >= _last[0] + 10:
                            _last[0] = pct
                            print('      ...download', pct, '%')
                    urllib.request.urlretrieve(base + 'en_ng_' + sex + '.zip', zip_path, reporthook=_report)
                    print('    download complete:', os.path.getsize(zip_path) // (1024*1024), 'MB')
                    if not zipfile.is_zipfile(zip_path):
                        raise RuntimeError('downloaded zip failed integrity check (truncated?)')
                else:
                    print('    zip already downloaded and verified, skipping fetch')

                if not os.path.exists(extract_dir):
                    print('    extracting ...')
                    os.makedirs(extract_dir, exist_ok=True)
                    with zipfile.ZipFile(zip_path) as zf:
                        zf.extractall(extract_dir)
                    print('    extraction complete')
                else:
                    print('    already extracted, skipping')

                # tsv format: <file_id>\t<transcription> (no header)
                id_to_text = {}
                with open(tsv_path, encoding='utf-8') as tf:
                    for line in tf:
                        parts = line.rstrip('\n').split('\t')
                        if len(parts) >= 2:
                            file_id = parts[0].strip()
                            text = parts[1].strip()
                            if file_id and text:
                                id_to_text[file_id] = text
                                # also index without extension, in case tsv already has one
                                id_to_text[os.path.splitext(file_id)[0]] = text

                wav_files = _glob.glob(extract_dir + '/**/*.wav', recursive=True)
                print('    found', len(wav_files), 'wav files, exporting ...')
                sex_added = 0
                for i, wav_path in enumerate(wav_files):
                    if i > 0 and i % 500 == 0:
                        print('      ...scanned', i, 'files, added so far:', added)
                    if lang_counts.get('en', 0) >= MAX_CLIPS_PER_LANG:
                        break
                    base_id = os.path.splitext(os.path.basename(wav_path))[0]
                    text = id_to_text.get(base_id) or id_to_text.get(os.path.basename(wav_path))
                    if not text:
                        continue
                    if export_clip(wav_path, text, 'en', label):
                        added += 1
                        sex_added += 1

                # Free disk immediately after this sex's clips are exported —
                # zip + extracted wavs are only needed transiently.
                import shutil as _shutil
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                if os.path.exists(extract_dir):
                    _shutil.rmtree(extract_dir, ignore_errors=True)
                print('    [' + label + '] ' + sex + ' done, added', sex_added, '- cleaned up raw download (' +
                      str(_shutil.disk_usage(WORKDIR).free // (1024**3)) + ' GB free)')
            except Exception as e:
                print('    [' + label + '] ' + sex + ' FAILED (continuing to next sex):', str(e)[:200])
        print('[' + label + '] added:', added)

    load_slr70_nigerian_english()

    # ── 10. Optional supplemental English source (HF mirror of NG Common Voice) ──
    # Community re-upload, should inherit Common Voice's CC0 license, but verify
    # the dataset card yourself before relying on it for commercial training.
    if lang_counts.get('en', 0) < MAX_CLIPS_PER_LANG:
        load_and_export('benjaminogbonna/nigerian_accented_english_dataset',
            {'split': 'train', 'streaming': True}, 'en', 'ng_common_voice_en',
            text_key='sentence')

    # ── Write metadata.csv ────────────────────────────────────────────
    with open(META_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=['file_name','transcription','duration_seconds','language_id']
        )
        writer.writeheader()
        writer.writerows(rows)

    print()
    print('metadata.csv written:', len(rows), 'rows | errors:', errors)
    print('Language breakdown:', lang_counts)

    disk_gb = sum(
        os.path.getsize(AUDIO_DIR + '/' + f)
        for f in os.listdir(AUDIO_DIR) if f.endswith('.wav')
    ) / 1e9
    print('Audio disk usage:', round(disk_gb, 2), 'GB')
