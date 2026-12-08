"""Build the standalone Run 0 notebook (stdlib only)."""
import json
import textwrap
from pathlib import Path

cells = []


def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=textwrap.dedent(s).strip() + '\n'))


def code(s):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                      source=textwrap.dedent(s).strip() + '\n'))


md('''
# AMSTR Run 0 — Recover the reference and freeze the data

Implements [Run 0 in the AMSTR plan](https://chatgpt.com/space/page_56cfc0f1ee588191b3254e298b3106d8).
Open in **Google Colab, select a GPU runtime, then Run all**. Installation, repository checkout,
dataset downloads, Google Drive mounting, reconstruction, evaluation and export happen here.
Drive authorization is interactive; no manual downloads or local helper scripts are required.
The confirmed checkpoint location is `MyDrive/svtrv2x_checkpoints/mixed_latin_indic_tiny_run2_tier1/best.pth`.
Use a fresh Python 3.10–3.12 Colab runtime. The full training-data audit downloads millions of
Latin crops and can require substantial disk space and hours; the download cell reports its size
and checks free space first. Turning it off makes this an explicitly incomplete Run 0.

This notebook **does not train**. It evaluates the same mixed checkpoint on both suites by default.
It never switches to `latest.pth`, initializes a missing checkpoint, repairs weights, or suppresses
state-dict mismatches. Checkpoint hashes, effective configuration, vocabulary order, dataset revisions,
source code, raw/decoded references, exclusions, predictions and timing are retained.

The old notebook concatenated **all Indic Parquet splits**, used that LMDB for training and evaluation,
and regenerated the vocabulary from those labels. This replay recreates that behavior for provenance,
but marks Indic results as in-sample. The Latin suites were also used for validation/model selection.
Neither is presented as a fresh untouched test. Original scene-image groups may be absent from crop
datasets; crop hashes detect exact duplicates but cannot establish scene-level independence.
The completion report blocks subsequent controlled training until unresolved provenance/grouping is resolved.
''')
code('''
from pathlib import Path
import sys, os, subprocess, json, hashlib, shutil, datetime, platform

WORK = Path('/content/amstr_run0').resolve()
WORK.mkdir(parents=True, exist_ok=True)
REPO = WORK / 'AMSTR'
OUT = WORK / ('results_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
OUT.mkdir()
REPO_URL = 'https://github.com/GodishalaAshwith/AMSTR.git'
# Pinned available implementation, NOT a claim that this was the original training revision.
CODE_REVISION = '54d2de5cbdf57e928fec207b0659e54e3afa150a'
ORIGINAL_CODE_REVISION = ''  # Fill only when recovered from original run records.
DOWNLOAD_TRAINING_DATA = True
SEED = 48
BATCH_SIZE = 64
CHECKPOINT_URL = ''  # Optional HTTPS alternative; default is the confirmed Drive file.
CHECKPOINT_DRIVE = '/content/drive/MyDrive/svtrv2x_checkpoints/mixed_latin_indic_tiny_run2_tier1/best.pth'
VOCAB_DRIVE = ''  # Optional exact original ordered dictionary; otherwise reconstruct and flag it.
VOCAB_URL = ''
CONFIG_URL = ''  # Optional original YAML if the checkpoint lacks its embedded config.
# Optional JSONL metadata from original data preparation: {sample_id, source_image_id}.
# URLs are downloaded here. Without scene groups, manifests are candidates, not training-approved.
GROUP_METADATA_URL = ''
# Historical dataset commits, if known; otherwise resolve once and persist in source_lock.json.
DATA_REVISIONS = {'topdu/OpenOCR-Data': None, 'darknight054/indicstr12-crops': None}
PERSIST_TO_DRIVE = True

def run(args, **kw):
    return subprocess.run([str(x) for x in args], check=True, **kw)
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()
def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
def line(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\\n')

assert (3, 10) <= sys.version_info[:2] <= (3, 12), 'Use a fresh Python 3.10–3.12 Colab runtime.'
run([sys.executable, '-m', 'pip', 'install', '-q', 'numpy==1.26.4',
     'opencv-python-headless==4.10.0.84', 'lmdb==1.5.1', 'PyYAML==6.0.2',
     'rapidfuzz==3.10.1', 'Pillow==11.0.0', 'tqdm==4.67.1',
     'huggingface_hub==0.27.1', 'pyarrow==18.1.0', 'timm==1.0.12', 'einops==0.8.0'])
# Keep the runtime's matched GPU torch/torchvision pair; install together if absent.
import importlib.util
if not importlib.util.find_spec('torch') or not importlib.util.find_spec('torchvision'):
    run([sys.executable, '-m', 'pip', 'install', 'torch==2.5.1', 'torchvision==0.20.1'])
import numpy as np, torch, torchvision
assert np.__version__ == '1.26.4', 'Restart the runtime after installation, then Run all.'
print('Runtime:', sys.version, torch.__version__, torchvision.__version__)
if not REPO.exists(): run(['git', 'clone', REPO_URL, REPO])
assert not subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain']).strip(), 'Dedicated checkout has edits.'
run(['git', '-C', REPO, 'checkout', '--detach', ORIGINAL_CODE_REVISION or CODE_REVISION])
os.chdir(REPO)
sys.path.insert(0, str(REPO))
REVISION = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
save('environment.json', {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
     'torchvision': torchvision.__version__, 'cuda': torch.version.cuda,
     'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', 'seed': SEED,
     'code_revision': REVISION, 'original_code_revision': ORIGINAL_CODE_REVISION or None})
(OUT / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
''')
md('''
## Recover the checkpoint
Only load a checkpoint you trust: the original training checkpoint includes Python objects and is
loaded with `weights_only=False`. The file is copied and hashed before use. Embedded training config
takes priority over the repository example. Download URLs, if configured, are used inside this cell.
''')
code('''
import urllib.request, copy, yaml
def fetch(url, dest):
    assert url.startswith('https://'), 'Use an HTTPS download URL.'
    tmp = Path(str(dest) + '.partial')
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return Path(dest)
if not CHECKPOINT_URL or VOCAB_DRIVE or PERSIST_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
ckpt_path = OUT / 'reference.pth'
if CHECKPOINT_URL:
    fetch(CHECKPOINT_URL, ckpt_path)
else:
    assert Path(CHECKPOINT_DRIVE).is_file(), f'Checkpoint missing: {CHECKPOINT_DRIVE}; no fallback is allowed.'
    shutil.copy2(CHECKPOINT_DRIVE, ckpt_path)
checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
embedded = checkpoint.get('config') if isinstance(checkpoint, dict) else None
config_origin = 'embedded_checkpoint'
if embedded:
    cfg = copy.deepcopy(dict(embedded))
else:
    config_origin = 'downloaded_config' if CONFIG_URL else 'repository_candidate'
    cp = fetch(CONFIG_URL, OUT / 'provided.yml') if CONFIG_URL else REPO / 'configs/rec/svtrv2/svtrv2x_tiny_mixed_latin_indic_run2_tier1.yml'
    cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
(OUT / 'original_config.yml').write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf-8')
save('checkpoint.json', {'sha256': sha(ckpt_path), 'config_origin': config_origin,
     'epoch': checkpoint.get('epoch'), 'global_step': checkpoint.get('global_step'),
     'saved_metrics': checkpoint.get('metrics'), 'same_checkpoint_for_latin_and_indic': True})
print('Checkpoint SHA256:', sha(ckpt_path), 'Configuration:', config_origin)
''')
md('''
## Download and lock the data
Sources: [OpenOCR-Data](https://huggingface.co/datasets/topdu/OpenOCR-Data) and
[IndicSTR12 crops](https://huggingface.co/datasets/darknight054/indicstr12-crops), as used by the
existing training notebook. A first run freezes the current source commits; later runs reuse them.
These are not automatically the historical commits. Indic files are read in sorted order using the
original inclusion rules (nonblank label, embedded image bytes, dimensions at least 8×8).
Original split/language/row IDs remain in the reconstruction ledger.
''')
code('''
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
lock_path = WORK / 'source_lock.json'
lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
for repo_id, requested in DATA_REVISIONS.items():
    revision = requested or lock.get(repo_id) or api.dataset_info(repo_id).sha
    lock[repo_id] = revision
lock_path.write_text(json.dumps(lock, indent=2))
save('source_lock.json', lock)
DATA = WORK / 'data'
patterns = ['evaluation/CUTE80/**', 'evaluation/SVTP/**']
if DOWNLOAD_TRAINING_DATA: patterns += ['Union14M-L-LMDB-Filtered/**']
import fnmatch
for repo_id, allow, dest in [
    ('topdu/OpenOCR-Data', patterns, DATA / 'openocr'),
    ('darknight054/indicstr12-crops', ['**/*.parquet', '*.parquet', 'README.md'], DATA / 'indic_raw')]:
    info = api.dataset_info(repo_id, revision=lock[repo_id], files_metadata=True)
    size = sum(f.size or 0 for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in allow))
    free = shutil.disk_usage(WORK).free
    print(repo_id, 'selected download GiB:', round(size/2**30, 2), 'free GiB:', round(free/2**30, 2))
    cached = sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()) if dest.exists() else 0
    assert free > max(0, size-cached) + 5*2**30, 'Insufficient disk; use a larger runtime/disk or disable full training audit.'
    snapshot_download(repo_id, repo_type='dataset', revision=lock[repo_id], allow_patterns=allow, local_dir=dest)
''')
code('''
import io, re, lmdb, unicodedata, sqlite3
import pyarrow.parquet as pq
from PIL import Image
from tqdm.auto import tqdm
indic_dir = DATA / ('indic_lmdb_' + lock['darknight054/indicstr12-crops'][:12])
indic_dir.mkdir(parents=True, exist_ok=True)
# Rebuild transactionally so an interrupted conversion is never accepted as a complete LMDB.
env = lmdb.open(str(indic_dir), map_size=64*2**30)
indic_rows, indic_chars = {}, set()
idx = 0
with (OUT / 'indic_reconstruction.jsonl').open('w', encoding='utf-8') as log:
    with env.begin(write=True) as txn:
        files = sorted((DATA / 'indic_raw').rglob('*.parquet'))
        assert files, 'No Indic Parquet files downloaded.'
        for pf in tqdm(files, desc='Indic Parquet reconstruction'):
            rel = pf.relative_to(DATA / 'indic_raw').as_posix()
            row_number = 0
            for rb in pq.ParquetFile(pf).iter_batches(batch_size=256):
                for row in rb.to_pylist():
                    row_number += 1
                    text = row.get('text', row.get('label'))
                    obj = row.get('image')
                    raw = obj.get('bytes') if isinstance(obj, dict) else obj
                    rec = {'parquet': rel, 'row': row_number, 'original_id': str(row.get('id', '')),
                           'original_split': next((s for s in ['validation','test','train'] if re.search(r'(^|[/_-])'+s+r'([/_-]|$)', rel)), 'unknown'),
                           'source_image_id': row.get('source_image_id')}
                    reason = None
                    if text is None or not str(text).strip(): reason = 'empty_label'
                    elif not isinstance(raw, bytes): reason = 'no_embedded_image_bytes'
                    else:
                        try:
                            with Image.open(io.BytesIO(raw)) as im: w, h = im.size
                            if w < 8 or h < 8: reason = 'dimension_below_8'
                        except Exception as e: reason = type(e).__name__
                    rec['exclusion'] = reason
                    if reason is None:
                        idx += 1
                        text = str(text).strip()
                        indic_chars.update(text)
                        txn.put(f'image-{idx:09d}'.encode(), raw)
                        txn.put(f'label-{idx:09d}'.encode(), text.encode('utf-8'))
                        txn.put(f'wh-{idx:09d}'.encode(), f'{w}_{h}'.encode())
                        rec['lmdb_index'] = idx
                        indic_rows[idx] = rec
                    line(log, rec)
        txn.put(b'num-samples', str(idx).encode())
env.close()
vocab = OUT / 'mixed_latin_indic_dict.txt'
vocab_origin = 'original_supplied' if VOCAB_URL or VOCAB_DRIVE else 'reconstructed_candidate'
if VOCAB_URL: fetch(VOCAB_URL, vocab)
elif VOCAB_DRIVE: shutil.copy2(VOCAB_DRIVE, vocab)
else:
    latin_chars = (REPO / 'tools/utils/EN_symbol_dict.txt').read_text(encoding='utf-8').splitlines()
    vocab.write_text(''.join(c + '\\n' for c in sorted(set(c for c in latin_chars if c.strip()) | indic_chars)), encoding='utf-8')
vocab_chars = set(vocab.read_text(encoding='utf-8').splitlines())
if cfg['Global'].get('use_space_char'): vocab_chars.add(' ')
save('vocabulary.json', {'origin': vocab_origin, 'sha256': sha(vocab), 'symbols': len(vocab_chars),
     'normalization': 'No Unicode normalization applied; NFC/NFD changes are audited separately.'})
print('Indic included:', idx, 'expected reported total: 23910;', 'vocabulary:', vocab_origin)
''')
md('''
## Freeze manifests and audit overlap
Manifests use resolvable `lmdb://absolute-path#image-NNNNNNNNN` image locators and retain raw
transcriptions. Script is inferred from Unicode names (not a language label). Exact RGB-pixel hashes
find duplicates across encodings. Historical roles are preserved: Indic belongs to both training and
replay, and CUTE80/SVTP to both validation and replay. No new split is invented or called held-out.
Optional original scene-image metadata can be downloaded above. Unknown groups remain unknown.
''')
code('''
groups = {}
if GROUP_METADATA_URL:
    gp = fetch(GROUP_METADATA_URL, OUT / 'group_metadata.jsonl')
    for s in gp.read_text(encoding='utf-8').splitlines():
        r = json.loads(s); groups[r['sample_id']] = r['source_image_id']

def script_of(text):
    names = ('LATIN','DEVANAGARI','BENGALI','GURMUKHI','GUJARATI','ORIYA','TAMIL','TELUGU','KANNADA','MALAYALAM','ARABIC')
    found = {n for c in text for n in names if n in unicodedata.name(c, '')}
    return '+'.join(sorted(found)) or 'unknown'

sources = [('CUTE80', DATA/'openocr/evaluation/CUTE80', ['validation','evaluation']),
           ('SVTP', DATA/'openocr/evaluation/SVTP', ['validation','evaluation']),
           ('IndicSTR12', indic_dir, ['train','evaluation'])]
if DOWNLOAD_TRAINING_DATA:
    configured = cfg['Train']['dataset'].get('latin_data_dir_list', [])
    assert configured, 'Cannot recover the Latin training sources from this configuration.'
    training_dirs = [DATA/'openocr/Union14M-L-LMDB-Filtered'/Path(p).name/'data.mdb' for p in configured]
    assert all(p.exists() for p in training_dirs), 'Configured training LMDBs were not found.'
    sources += [('Union14M/'+p.parent.name, p.parent, ['train']) for p in training_dirs]
db = sqlite3.connect(OUT / 'audit.sqlite')
db.execute('CREATE TABLE samples (id TEXT, source TEXT, roles TEXT, pixel_hash TEXT, scene TEXT, script TEXT, oov TEXT, nfc_changed INTEGER)')
manifest_files = {s: (OUT/f'{s}_manifest.jsonl').open('w', encoding='utf-8') for s in ['train','validation','evaluation']}
eval_index = {}
counts = {}
with (OUT/'manifest_exclusions.jsonl').open('w', encoding='utf-8') as bad:
    for source, path, roles in sources:
        assert (path/'data.mdb').exists(), f'Missing LMDB {path}'
        env = lmdb.open(str(path), readonly=True, lock=False, readahead=False)
        count = 0
        with env.begin() as txn:
            total = int(txn.get(b'num-samples'))
            for i in tqdm(range(1, total+1), desc=source):
                sid = f'{source}:{i:09d}'
                try:
                    raw = txn.get(f'image-{i:09d}'.encode())
                    label = txn.get(f'label-{i:09d}'.encode()).decode('utf-8')
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = im.convert('RGB'); w,h = rgb.size
                        pixel = hashlib.sha256(f'{w},{h}:'.encode()+rgb.tobytes()).hexdigest()
                except Exception as e:
                    line(bad, {'sample_id':sid, 'reason':str(e)}); continue
                meta = indic_rows.get(i, {}) if source == 'IndicSTR12' else {}
                scene = groups.get(sid) or meta.get('source_image_id')
                rec = {'sample_id':sid, 'image_path':f'lmdb://{path}#image-{i:09d}',
                       'transcription':label, 'source':source, 'script':script_of(label),
                       'source_image_id':str(scene) if scene is not None else None,
                       'image_sha256':hashlib.sha256(raw).hexdigest(), 'pixel_sha256':pixel,
                       'oov':sorted(set(label)-vocab_chars), 'nfc_changed':unicodedata.normalize('NFC',label)!=label,
                       'nfd_changed':unicodedata.normalize('NFD',label)!=label, 'original_metadata':meta}
                for role in roles: line(manifest_files[role], dict(rec, split=role))
                db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)',
                           (sid, source, ','.join(roles), pixel, rec['source_image_id'], rec['script'], ''.join(rec['oov']), int(rec['nfc_changed'])))
                if 'evaluation' in roles: eval_index[(str(path.resolve()),i)] = rec
                count += 1
        env.close()
        db.commit(); counts[source] = {'declared':total, 'readable':count, 'excluded':total-count}
for f in manifest_files.values(): f.close()
for column in ['id','pixel_hash','scene']:
    db.execute(f'CREATE INDEX idx_{column} ON samples ({column})')
db.commit()
audit = {'counts':counts, 'unknown_scene_groups':db.execute('SELECT COUNT(*) FROM samples WHERE scene IS NULL').fetchone()[0],
         'duplicate_sample_ids':db.execute('SELECT COUNT(*) FROM (SELECT id FROM samples GROUP BY id HAVING COUNT(*)>1)').fetchone()[0],
         'duplicate_pixel_groups':db.execute('SELECT COUNT(*) FROM (SELECT pixel_hash FROM samples GROUP BY pixel_hash HAVING COUNT(*)>1)').fetchone()[0],
         'oov_samples':db.execute("SELECT COUNT(*) FROM samples WHERE oov != ''").fetchone()[0],
         'nfc_changed_samples':db.execute('SELECT SUM(nfc_changed) FROM samples').fetchone()[0],
         'script_counts':db.execute('SELECT source,script,COUNT(*) FROM samples GROUP BY source,script').fetchall()}
with (OUT/'cross_split_overlap.jsonl').open('w',encoding='utf-8') as f:
    for key in ['pixel_hash','scene']:
        for value, in db.execute(f"SELECT {key} FROM samples WHERE {key} IS NOT NULL GROUP BY {key} HAVING MAX(roles LIKE '%train%') AND MAX(roles LIKE '%validation%' OR roles LIKE '%evaluation%')"):
            rows = db.execute(f'SELECT id,roles FROM samples WHERE {key}=?',(value,)).fetchall()
            line(f, {'key':key,'value':value,'members':rows})
save('data_audit.json',audit)
save('manifest_hashes.json',{p.name:sha(p) for p in OUT.glob('*manifest.jsonl')})
print(json.dumps(audit, ensure_ascii=False, indent=2))
''')
md('''
## Strict model loading and decoder trace
GTC means `GTCDecoder.gtc_decoder` → **SMTRDecoder** → `gtc_pred` → **SMTRLabelDecode**.
CTC means **RCTCDecoder** → `ctc_pred` → **CTCLabelDecode**. The original `RecGTCMetric`
returns CTC accuracy as `acc` and SMTR accuracy as `gtc_acc`. These are distinct predictions;
the notebook never substitutes CTC for GTC. All state keys and tensor shapes must match exactly.
''')
code('''
import random, inspect
from openrec.modeling import build_model
from openrec.postprocess import build_post_process
from openrec.metrics import build_metric
from tools.data.ratio_dataset_tvresize import RatioDataSetTVResize
from openrec.preprocess import transform
from tools.utils.logging import get_logger
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cfg['Global']['character_dict_path'] = str(vocab)
# Global config is merged into postprocessing; also replace all nested dataset dictionary paths.
def replace_vocab(obj):
    if isinstance(obj, dict):
        for k,v in obj.items():
            if k == 'character_dict_path': obj[k] = str(vocab)
            else: replace_vocab(v)
    elif isinstance(obj,list):
        for v in obj: replace_vocab(v)
replace_vocab(cfg)
assert cfg['Architecture']['Decoder']['name'] == 'GTCDecoder'
assert cfg['Architecture']['Decoder']['infer_gtc'] is True
assert cfg['Architecture']['Decoder']['gtc_decoder']['name'] == 'SMTRDecoder'
assert cfg['Eval']['dataset']['name'] == 'RatioDataSetTVResize'
assert not cfg['Eval']['dataset'].get('padding',True), 'This audit requires the original deterministic padding=False recipe.'
post = build_post_process(copy.deepcopy(cfg['PostProcess']), copy.deepcopy(cfg['Global']))
cfg['Architecture']['Decoder']['out_channels'] = post.get_character_num()
model = build_model(copy.deepcopy(cfg['Architecture']))
state = checkpoint.get('state_dict', checkpoint)
model.load_state_dict(state, strict=True)
model.to(device).eval()
del checkpoint, state
baseline_id = ('reference-candidate-' if ORIGINAL_CODE_REVISION and vocab_origin == 'original_supplied' else 'replacement-') + sha(ckpt_path)[:12] + '-' + REVISION[:8]
save('model_record.json', {'baseline_id':baseline_id, 'parameters':sum(p.numel() for p in model.parameters()),
                         'strict_load':True, 'gtc':'SMTRDecoder', 'ctc':'RCTCDecoder'})
(OUT/'resolved_config.yml').write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf-8')
run(['git','archive','--format=zip','--output='+str(OUT/'source.zip'),REVISION])
trace_files = ['openrec/modeling/decoders/__init__.py','openrec/postprocess/__init__.py',
               'openrec/postprocess/smtr_postprocess.py','openrec/postprocess/ctc_postprocess.py',
               'openrec/metrics/rec_metric.py','openrec/metrics/rec_metric_gtc.py',
               'tools/data/ratio_dataset_tvresize.py','tools/data/ratio_sampler.py']
save('code_hashes.json',{p:sha(REPO/p) for p in trace_files})
print(baseline_id, device)
''')
md('''
## Evaluate each original image exactly once
The legacy dataset recursively replaces failures and its sampler defaults to training mode (which
can duplicate the last batch). Here we use its exact transforms and resizing, but explicitly log
failures and consume each sample ID once in ratio buckets. This is a **documented protocol correction**:
any difference in counts must be reconciled, not hidden. Both raw and label-encoder-decoded targets
are saved, because encoding can drop out-of-vocabulary symbols.

Repository scores use decoded references, lowercase and space removal according to `RecGTCMetric`;
strict scores use unchanged source transcriptions. Confidence is the repository decoder's mean token
confidence. Nonfinite empty-prediction confidence is recorded as null. Timing is synchronized batch
forward time, not camera latency or a hardware-matched reproduction of historical FPS.
''')
code('''
import time, contextlib, math
from collections import defaultdict
from torch.utils.data._utils.collate import default_collate
predictions = []
timings = []
legacy_metrics = {}
exclusions = []
use_amp = bool(cfg['Global'].get('use_amp',False) and device.type == 'cuda')
def sync():
    if device.type == 'cuda': torch.cuda.synchronize()
def confidence(v):
    v = float(v)
    return v if math.isfinite(v) else None
with (OUT/'predictions.jsonl').open('w',encoding='utf-8') as fp, (OUT/'evaluation_exclusions.jsonl').open('w',encoding='utf-8') as fe:
    for source, path, roles in sources:
        if 'evaluation' not in roles: continue
        ec = copy.deepcopy(cfg)
        ec['Eval']['dataset']['data_dir_list'] = [str(path)]
        ec['Eval']['dataset']['ratio_list'] = 1.0
        ec['Eval']['loader'].update(shuffle=False, drop_last=False, num_workers=0)
        ds = RatioDataSetTVResize(ec,'Eval',get_logger())
        metric = build_metric(copy.deepcopy(cfg['Metric']))
        buffers = defaultdict(list)
        def infer(items):
            batch = default_collate([v[0] for v in items])
            tensors = [t.to(device) for t in batch]
            arrays = [t.numpy() for t in batch]
            sync(); start = time.perf_counter()
            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(tensors[0], data=tensors[1:])
            sync(); elapsed = time.perf_counter()-start
            assert isinstance(pred,dict) and {'ctc_pred','gtc_pred'} <= pred.keys()
            result = post(pred,arrays)
            (gtc,gt), (ctc,ct) = result
            assert len(gtc) == len(ctc) == len(items)
            metric(result,arrays)
            timings.append({'source':source,'batch_size':len(items),'forward_seconds':elapsed})
            for j,(_,rec) in enumerate(items):
                r = {'sample_id':rec['sample_id'],'source':source,'script':rec['script'],
                     'reference':rec['transcription'],'ctc_reference':ct[j][0],'gtc_reference':gt[j][0],
                     'ctc_text':ctc[j][0],'gtc_text':gtc[j][0],
                     'ctc_score':confidence(ctc[j][1]),'gtc_score':confidence(gtc[j][1])}
                line(fp,r); predictions.append(r)
        for index in tqdm(ds.wh_ratio_sort,desc='Evaluate '+source):
            lno, ino = map(int,ds.data_idx_order_list[index])
            rec = eval_index.get((str(path.resolve()),ino))
            if rec is None: continue  # Manifest exclusion already recorded.
            ratio = int(ds.wh_ratio[index])
            try:
                raw,label = ds.get_lmdb_sample_info(ds.lmdb_sets[lno]['txn'],ino)
                value = transform({'image':raw,'label':label},ds.ops[:-1])
                if value is None: raise ValueError('label_or_image_transform_rejected')
                value = ds.resize_norm_img(value,ratio,padding=ds.padding)
                if value is None: raise ValueError('resize_rejected')
                value = transform(value,ds.ops[-1:])
                if value is None: raise ValueError('KeepKeys_rejected')
            except Exception as e:
                r = {'sample_id':rec['sample_id'],'reason':str(e)}
                exclusions.append(r); line(fe,r); continue
            buffers[ratio].append((value,rec))
            if len(buffers[ratio]) >= BATCH_SIZE:
                infer(buffers[ratio]); buffers[ratio] = []
        for items in buffers.values():
            if items: infer(items)
        legacy_metrics[source] = metric.get_metric()
assert len({r['sample_id'] for r in predictions}) == len(predictions), 'Duplicate evaluated IDs.'
assert len(predictions)+len(exclusions) == len(eval_index), 'Unaccounted evaluation images.'
save('repository_metrics.json',legacy_metrics)
save('timing.json',timings)
''')
code('''
from rapidfuzz.distance import Levenshtein
import string
metric_flags = cfg['Metric']
def normalized(s):
    if metric_flags.get('ignore_space',True): s = s.replace(' ','')
    if metric_flags.get('is_filter',False): s = ''.join(c for c in s if c in string.ascii_letters+string.digits)
    return s.lower()  # RecGTCMetric creates RecMetric with its default is_lower=True.
def summarize(rows):
    n = len(rows)
    if not n: return {'count':0}
    result = {'count':n}
    for decoder in ['ctc','gtc']:
        pairs = [(normalized(r[decoder+'_text']),normalized(r[decoder+'_reference'])) for r in rows]
        result[decoder+'_accuracy_percent'] = 100*sum(a==b for a,b in pairs)/(n+1e-5)
        result[decoder+'_ned'] = 1-sum(Levenshtein.normalized_distance(a,b) for a,b in pairs)/(n+1e-5)
        result[decoder+'_strict_raw_percent'] = 100*sum(r[decoder+'_text']==r['reference'] for r in rows)/n
        result[decoder+'_altered_reference_count'] = sum(r[decoder+'_reference']!=r['reference'] for r in rows)
    return result
summary = {}
for key in ['CUTE80','SVTP','Latin','IndicSTR12']:
    summary[key] = summarize([r for r in predictions if r['source'] == key or (key=='Latin' and r['source'] in ['CUTE80','SVTP'])])
summary['Indic_by_script'] = {s:summarize([r for r in predictions if r['source']=='IndicSTR12' and r['script']==s])
                            for s in sorted({r['script'] for r in predictions if r['source']=='IndicSTR12'})}
for source, m in legacy_metrics.items():
    assert abs(summary[source]['ctc_accuracy_percent']/100-m['acc']) < 1e-8
    assert abs(summary[source]['gtc_accuracy_percent']/100-m['gtc_acc']) < 1e-8
targets = {'Latin':(933,76.80,77.55),'IndicSTR12':(23910,95.51,95.53)}
comparison = {}
for suite,(n,c,g) in targets.items():
    actual = summary[suite]
    comparison[suite] = {'reported_count':n,'observed_count':actual['count'],
                         'ctc_delta_pp':actual.get('ctc_accuracy_percent',0)-c,
                         'gtc_delta_pp':actual.get('gtc_accuracy_percent',0)-g,
                         'matches_rounded_report':actual['count']==n and round(actual['ctc_accuracy_percent'],2)==c and round(actual['gtc_accuracy_percent'],2)==g}
save('summary.json',summary); save('reference_comparison.json',comparison)
print(json.dumps(comparison,indent=2))
''')
md('''
## Completion record and export
Matching rounded accuracy alone does not prove that the historical artifacts were recovered.
The report separates replay results from readiness for Runs 1–4. Historical training/validation
manifests are immutable evidence, not an approved replacement split. Resolve scene grouping and
overlap in a new versioned protocol before training; never move crops between splits individually.
''')
code('''
blockers = []
if not ORIGINAL_CODE_REVISION: blockers.append('Original code revision not recovered; pinned current candidate recorded.')
if vocab_origin != 'original_supplied': blockers.append('Original ordered vocabulary was reconstructed, not independently authenticated.')
if config_origin == 'repository_candidate': blockers.append('Original resolved configuration not recovered.')
if not all(DATA_REVISIONS.values()): blockers.append('Historical dataset commits unknown; downloaded commits frozen as candidates.')
if not DOWNLOAD_TRAINING_DATA: blockers.append('Full Latin training manifests and overlap audit were not run.')
if audit['unknown_scene_groups']: blockers.append('Source-image groups missing; scene-level disjointness cannot be certified.')
if audit['duplicate_sample_ids']: blockers.append('Duplicate sample IDs found.')
if exclusions or any(c['excluded'] for c in counts.values()): blockers.append('Excluded samples require reconciliation; see exclusion logs.')
if not all(c['matches_rounded_report'] for c in comparison.values()): blockers.append('Replayed counts/accuracies differ from the published reference.')
blockers.append('Historical Indic train/evaluation overlap and Latin validation/evaluation overlap require a new frozen disjoint protocol before controlled runs.')
report = {'baseline_id':baseline_id,'evaluation_executed':True,'run0_complete':not blockers,
          'ready_for_controlled_training':False,'blockers':blockers,
          'protocol_changes':['Unique sample traversal; no recursive replacement or padded duplicate batches.',
                              'Explicit per-image exclusions and raw-reference scores added.'],
          'historical_data_roles':{'IndicSTR12':'train + evaluation','CUTE80/SVTP':'validation + evaluation'},
          'comparison':comparison}
save('completion.json',report)
try:
    (OUT/'executed_notebook_cells.py').write_text('\\n\\n# --- cell ---\\n\\n'.join(get_ipython().history_manager.input_hist_raw),encoding='utf-8')
except NameError:
    pass
(OUT/'READ_ME.txt').write_text('Run 0 replay completed. Consult completion.json before training.\\n'
    + '\\n'.join('- '+b for b in blockers),encoding='utf-8')
db.close()
save('artifact_hashes.json',{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='artifact_hashes.json'})
archive = shutil.make_archive(str(OUT), 'zip', OUT)
if PERSIST_TO_DRIVE:
    destination = Path('/content/drive/MyDrive/svtrv2x_checkpoints/run0_records')
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copy2(archive,destination/Path(archive).name)
    print('Saved to Drive:',destination/Path(archive).name)
print(json.dumps(report,indent=2))
print('Local archive:',archive)
# Optional browser download, entirely inside the notebook:
# from google.colab import files
# files.download(archive)
''')

if __name__ == '__main__':
    notebook = dict(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11.0'},
        'colab': {'name': 'AMSTR_Run0_Reference_Recovery.ipynb'}, 'accelerator': 'GPU'},
        nbformat=4, nbformat_minor=5)
    for i,c in enumerate(cells): c['id'] = f'run0-{i:02d}'
    dest = Path(__file__).resolve().parents[1] / 'AMSTR_Run0_Reference_Recovery.ipynb'
    dest.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(dest)
