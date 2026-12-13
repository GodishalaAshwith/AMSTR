"""Run 1 pipeline, embedded verbatim in AMSTR_Run1_Local.ipynb.

Only --smoke runs synthetic data. Normal runs require an existing Run 0 record.
"""
import argparse
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import time
import urllib.request
import zipfile


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def rows(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def emit(f, row):
    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def source_checkout(work, revision):
    assert len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)
    archive = work / ('source_' + revision + '.zip')
    if not archive.exists():
        temp = archive.with_suffix('.partial')
        urllib.request.urlretrieve('https://codeload.github.com/GodishalaAshwith/AMSTR/zip/' + revision, temp)
        temp.replace(archive)
    dest = work / 'source'
    dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        roots = {name.split('/')[0] for name in z.namelist()}
        assert len(roots) == 1
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            assert target.is_relative_to(dest.resolve())
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                data = z.read(info)
                if target.exists():
                    assert hashlib.sha256(data).hexdigest() == sha(target), f'Modified cached source: {target}'
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
    return dest / next(iter(roots))


class Images:
    """Read LMDB locators, rebasing old Run 0 paths after moving the work folder."""
    def __init__(self, data_root):
        self.root = Path(data_root)
        self.envs = {}

    def resolve(self, locator):
        path, key = locator.removeprefix('lmdb://').rsplit('#', 1)
        # Prefer relocated data over a stale but still existing original path.
        normalized = path.replace('\\', '/')
        if '/data/' in normalized:
            candidate = self.root / normalized.split('/data/', 1)[1]
        else:
            candidate = Path(path)
        if not (candidate / 'data.mdb').is_file():
            candidate = Path(path)
        if not (candidate / 'data.mdb').is_file():
            raise FileNotFoundError(f'LMDB missing: {candidate}; check DATA_ROOT or enable downloads.')
        return candidate.resolve(), key.encode()

    def read(self, locator):
        import lmdb
        path, key = self.resolve(locator)
        if path not in self.envs:
            self.envs[path] = lmdb.open(str(path), readonly=True, lock=False, readahead=False)
        with self.envs[path].begin() as txn:
            value = txn.get(key)
        if value is None:
            raise ValueError(f'Missing image key: {locator}')
        return value

    def close(self):
        for env in self.envs.values():
            env.close()
        self.envs.clear()


def ensure_data(run0, root, enabled):
    """Reuse Run 0 cache; download locked versions and rebuild Indic if needed."""
    if not enabled:
        return
    from huggingface_hub import snapshot_download
    lock = json.loads((run0 / 'source_lock.json').read_text())
    required = [root / 'openocr' / 'Union14M-L-LMDB-Filtered' / name / 'data.mdb'
                for name in ['filter_train_easy', 'filter_train_normal', 'filter_train_medium', 'filter_train_hard', 'filter_train_challenging']]
    required += [root / 'openocr/evaluation' / name / 'data.mdb' for name in ['CUTE80', 'SVTP']]
    if not all(p.exists() for p in required):
        snapshot_download('topdu/OpenOCR-Data', repo_type='dataset', revision=lock['topdu/OpenOCR-Data'],
                          allow_patterns=['Union14M-L-LMDB-Filtered/**', 'evaluation/CUTE80/**', 'evaluation/SVTP/**'],
                          local_dir=root / 'openocr')
    indic = root / ('indic_lmdb_' + lock['darknight054/indicstr12-crops'][:12])
    if not (indic / 'data.mdb').exists():
        import lmdb
        import pyarrow.parquet as pq
        from PIL import Image
        raw_dir = root / 'indic_raw'
        snapshot_download('darknight054/indicstr12-crops', repo_type='dataset', revision=lock['darknight054/indicstr12-crops'],
                          allow_patterns=['**/*.parquet', '*.parquet'], local_dir=raw_dir)
        indic.mkdir(parents=True, exist_ok=True)
        files = sorted(raw_dir.rglob('*.parquet'))
        assert files, 'Indic Parquet files missing.'
        env = lmdb.open(str(indic), map_size=max(512 * 2**20, 8 * sum(p.stat().st_size for p in files)))
        n = 0
        with env.begin(write=True) as txn:
            for p in files:
                for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
                    for r in batch.to_pylist():
                        text = r.get('text', r.get('label'))
                        image = r.get('image')
                        data = image.get('bytes') if isinstance(image, dict) else image
                        if text is None or not str(text).strip() or not isinstance(data, bytes):
                            continue
                        try:
                            with Image.open(io.BytesIO(data)) as im:
                                w, h = im.size
                            if w < 8 or h < 8:
                                continue
                        except Exception:
                            continue
                        n += 1
                        txn.put(f'image-{n:09d}'.encode(), data)
                        txn.put(f'label-{n:09d}'.encode(), str(text).strip().encode('utf-8'))
                        txn.put(f'wh-{n:09d}'.encode(), f'{w}_{h}'.encode())
            txn.put(b'num-samples', str(n).encode())
        env.close()


def freeze(run0, out, images, cfg, settings):
    """Disk-backed records, transitive scene/pixel groups, frozen disjoint manifests."""
    from PIL import Image
    vocab = set((run0 / 'mixed_latin_indic_dict.txt').read_text(encoding='utf-8').splitlines())
    if cfg['Global'].get('use_space_char'):
        vocab.add(' ')
    maximum = cfg['Global']['max_text_length']
    inputs = {name: sha(run0 / name) for name in ['train_manifest.jsonl', 'evaluation_manifest.jsonl', 'mixed_latin_indic_dict.txt']}
    original_hashes = json.loads((run0 / 'manifest_hashes.json').read_text())
    for name in ['train_manifest.jsonl', 'evaluation_manifest.jsonl']:
        assert original_hashes[name] == inputs[name], f'Run 0 manifest changed: {name}'
    signature = dict(inputs=inputs, seed=settings['split_seed'], fraction=settings['val_fraction'],
                     max_length=maximum, oov='reject_entire_sample', normalization='none',
                     scene_metadata_sha256=sha(settings['group_metadata']) if settings.get('group_metadata') else None)
    marker = out / 'frozen.json'
    if marker.exists():
        frozen = json.loads(marker.read_text())
        assert frozen['signature'] == signature, 'Split settings changed. Use a new RUN_NAME.'
        for name, digest in frozen['hashes'].items():
            assert sha(out / name) == digest, f'Frozen artifact changed: {name}'
        return frozen
    # An interrupted preparation is rebuilt; it never appears frozen until the final marker exists.
    db = sqlite3.connect(out / 'split_work.sqlite')
    db.executescript('DROP TABLE IF EXISTS records; CREATE TABLE records (id TEXT PRIMARY KEY, pixel TEXT, grp TEXT, role INTEGER, split TEXT, payload TEXT);')
    group_map = {}
    if settings.get('group_metadata'):
        group_map = {r['sample_id']: str(r['source_image_id']) for r in rows(settings['group_metadata'])}
    unknown = 0
    excluded_ids = set()
    rejected = 0
    with (out / 'data_exclusions.jsonl').open('w', encoding='utf-8') as log:
        for filename in ['evaluation_manifest.jsonl', 'train_manifest.jsonl']:
            for r in rows(run0 / filename):
                if r['sample_id'] in excluded_ids:
                    continue
                if db.execute('SELECT 1 FROM records WHERE id=?', (r['sample_id'],)).fetchone():
                    continue
                label = r['transcription']
                reason = 'empty_label' if not label else 'oov' if set(label) - vocab else 'length_above_limit' if len(label) > maximum else None
                if reason:
                    excluded_ids.add(r['sample_id'])
                    emit(log, dict(sample_id=r['sample_id'], reason=reason, length=len(label), oov=sorted(set(label)-vocab)))
                    rejected += 1
                    continue
                raw = images.read(r['image_path'])
                assert hashlib.sha256(raw).hexdigest() == r['image_sha256'], f"Image content changed: {r['sample_id']}"
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                r['ratio'] = max(1, min(8, round(w / h)))
                path, key = images.resolve(r['image_path'])
                r['image_path'] = f'lmdb://{path.as_posix()}#{key.decode()}'
                r['domain'] = 'Indic' if r['source'] == 'IndicSTR12' else 'Latin'
                scene = group_map.get(r['sample_id']) or r.get('source_image_id')
                group = 'scene:' + str(scene) if scene else 'pixel:' + r['pixel_sha256']
                unknown += int(not scene)
                r['source_image_id'] = scene
                official = r.get('original_metadata', {}).get('original_split', 'unknown')
                if r['source'] in ['CUTE80', 'SVTP'] or (r['domain'] == 'Indic' and official == 'test'):
                    role = 3
                elif r['domain'] == 'Indic' and official == 'validation':
                    role = 2
                else:
                    role = 1
                db.execute('INSERT INTO records VALUES (?,?,?,?,?,?)', (r['sample_id'], r['pixel_sha256'], group, role, '', json.dumps(r, ensure_ascii=False)))
                if db.total_changes % 10000 == 0:
                    db.commit()
                    print('Indexed', db.total_changes, 'samples', flush=True)
    db.commit()
    db.executescript('CREATE INDEX pixel_idx ON records(pixel); CREATE INDEX group_idx ON records(grp);')
    # Only duplicate-image connections need union-find memory; singleton crops stay on disk.
    parents = {}
    def find(x):
        while x in parents and parents[x] != x:
            x = parents[x]
        return x
    for pixel, in db.execute('SELECT pixel FROM records GROUP BY pixel HAVING COUNT(DISTINCT grp)>1'):
        names = [r[0] for r in db.execute('SELECT DISTINCT grp FROM records WHERE pixel=?', (pixel,))]
        root = min(find(x) for x in names)
        for name in names:
            parents[find(name)] = root
    for name in list(parents):
        root = find(name)
        db.execute('UPDATE records SET grp=? WHERE grp=?', (root, name))
    db.commit()
    conflict_groups = set()
    # Duplicate pixels with conflicting labels are quarantined as a whole connected group.
    for pixel, in db.execute('SELECT pixel FROM records GROUP BY pixel HAVING COUNT(*)>1'):
        dup = db.execute('SELECT grp,payload FROM records WHERE pixel=?', (pixel,)).fetchall()
        if len({json.loads(p)['transcription'] for _, p in dup}) > 1:
            conflict_groups.update(g for g, _ in dup)
    for group, role in db.execute('SELECT grp,MAX(role) FROM records GROUP BY grp'):
        h = int(hashlib.sha256(f"{settings['split_seed']}:{group}".encode()).hexdigest()[:16], 16) / 2**64
        split = 'quarantine' if group in conflict_groups else 'test' if role == 3 else 'validation' if role == 2 or h < settings['val_fraction'] else 'train'
        db.execute('UPDATE records SET split=? WHERE grp=?', (split, group))
    db.commit()
    counts = {}
    for split in ['train', 'validation', 'test', 'quarantine']:
        counts[split] = {}
        with (out / f'{split}.jsonl').open('w', encoding='utf-8') as f:
            for group, payload in db.execute('SELECT grp,payload FROM records WHERE split=? ORDER BY id', (split,)):
                r = json.loads(payload)
                r.update(group_id=group, split=split)
                emit(f, r)
                key = r['domain'] + '/' + r['script']
                counts[split][key] = counts[split].get(key, 0) + 1
    assert db.execute('SELECT COUNT(*) FROM (SELECT grp FROM records GROUP BY grp HAVING COUNT(DISTINCT split)>1)').fetchone()[0] == 0
    assert db.execute('SELECT COUNT(*) FROM (SELECT pixel FROM records GROUP BY pixel HAVING COUNT(DISTINCT split)>1)').fetchone()[0] == 0
    db.close()
    for split in ['train', 'validation']:
        for domain in ['Latin', 'Indic']:
            assert any(k.startswith(domain + '/') and n > 0 for k, n in counts[split].items()), f'{split} lacks {domain} samples.'
    frozen = dict(signature=signature, counts=counts, exclusions=rejected, unknown_scene_groups=unknown,
                  status='exploratory_crop_grouped' if unknown else 'scene_grouped',
                  conflicts=len(conflict_groups), hashes={f'{s}.jsonl':sha(out / f'{s}.jsonl') for s in ['train','validation','test','quarantine']})
    write_json(marker, frozen)
    return frozen


def build_config(run0, out, seed):
    import yaml
    cfg = yaml.safe_load((run0 / 'resolved_config.yml').read_text(encoding='utf-8'))
    cfg['Architecture']['Encoder'].update(use_se_stem=False, use_2d_pos_embed=False, use_pos_embed=False)
    assert cfg['Architecture']['Encoder']['use_moe'] and cfg['Architecture']['Encoder']['use_jumble'] and cfg['Architecture']['Encoder']['use_self_distill']
    assert cfg['Architecture']['Encoder']['moe_num_experts'] == 4 and cfg['Architecture']['Encoder']['moe_topk'] == 1
    cfg['Global'].update(seed=seed, checkpoints=None, pretrained_model=None, output_dir=str(out))
    vocab = out / 'vocabulary.txt'
    shutil.copy2(run0 / 'mixed_latin_indic_dict.txt', vocab)
    def rewrite(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == 'character_dict_path': obj[k] = str(vocab)
                else: rewrite(v)
        elif isinstance(obj, list):
            for v in obj: rewrite(v)
    rewrite(cfg)
    assert cfg['Architecture']['Decoder']['infer_gtc']
    return cfg


class Samples:
    """SQLite lookup keeps millions of payloads out of Python RAM; no recursive replacement."""
    def __init__(self, out, images, cfg):
        from openrec.preprocess import create_operators
        from tools.data.ratio_dataset_tvresize import RatioDataSetTVResize
        from torchvision import transforms as T
        self.images = images
        self.db = sqlite3.connect(out / 'samples.sqlite')
        self.db.execute('DROP TABLE IF EXISTS samples')
        self.db.execute('CREATE TABLE samples (i INTEGER PRIMARY KEY, split TEXT, domain TEXT, ratio INTEGER, payload TEXT)')
        for split in ['train', 'validation', 'test']:
            self.db.executemany('INSERT INTO samples(split,domain,ratio,payload) VALUES (?,?,?,?)',
                ((split, r['domain'], r['ratio'], json.dumps(r, ensure_ascii=False)) for r in rows(out / f'{split}.jsonl')))
        self.db.commit()
        self.db.execute('CREATE INDEX sample_lookup ON samples(split,domain,ratio)')
        self.train_ops = create_operators(copy.deepcopy(cfg['Train']['dataset']['transforms']), cfg['Global'])
        self.plain_train_ops = create_operators([copy.deepcopy(t) for t in cfg['Train']['dataset']['transforms'] if 'PARSeqAugPIL' not in t], cfg['Global'])
        self.fallback_log = out / 'augmentation_fallbacks.jsonl'
        self.eval_ops = create_operators(copy.deepcopy(cfg['Eval']['dataset']['transforms']), cfg['Global'])
        resize = RatioDataSetTVResize.__new__(RatioDataSetTVResize)
        resize.padding_rand = False
        resize.padding_doub = False
        resize.error = 0
        resize.base_shape = [[64,64],[96,48],[112,40],[128,32]]
        resize.base_h = 32
        resize.interpolation = T.InterpolationMode.BICUBIC
        resize.transforms = T.Compose([T.ToTensor(), T.Normalize(0.5,0.5)])
        self.resize = resize
        self.pools = {}
        import numpy as np
        for domain in ['Latin','Indic']:
            for ratio in range(1,9):
                self.pools[domain,ratio] = np.array([r[0] for r in self.db.execute('SELECT i FROM samples WHERE split="train" AND domain=? AND ratio=?',(domain,ratio))],dtype=np.int64)
        self.ratios = [r for r in range(1,9) if len(self.pools['Latin',r]) and len(self.pools['Indic',r])]
        assert self.ratios, 'No shared aspect-ratio buckets for balanced training.'
        omitted = {f'{d}/{r}':len(v) for (d,r),v in self.pools.items() if len(v) and r not in self.ratios}
        write_json(out/'sampling.json', dict(shared_ratios=self.ratios, omitted_training_buckets=omitted, policy='60/40 with replacement in shared aspect buckets'))
        assert not omitted, 'Training has unmatched ratio buckets. Revise the sampling protocol explicitly; see sampling.json.'

    def item(self, index, training):
        from openrec.preprocess import transform
        r = json.loads(self.db.execute('SELECT payload FROM samples WHERE i=?', (int(index),)).fetchone()[0])
        ops = self.train_ops if training else self.eval_ops
        raw = self.images.read(r['image_path'])
        data = transform(dict(image=raw, label=r['transcription']), ops[:-1])
        assert data is not None, f"Unexpected transform exclusion: {r['sample_id']}"
        data = self.resize.resize_norm_img(data,r['ratio'],padding=False)
        if data is None and training:
            # PARSeq can rotate a wide crop into a tall one. Keep the same sample, not a random replacement.
            data = transform(dict(image=raw,label=r['transcription']),self.plain_train_ops[:-1])
            data = self.resize.resize_norm_img(data,r['ratio'],padding=False)
            with self.fallback_log.open('a',encoding='utf-8') as f:
                emit(f,dict(sample_id=r['sample_id'],reason='augmentation_changed_aspect_ratio',action='same_image_without_augmentation'))
        assert data is not None, f"Unexpected resize exclusion: {r['sample_id']}"
        return transform(data,ops[-1:]), r

    def train_batch(self, step, seed, batch_size):
        import numpy as np
        rng = np.random.default_rng(seed + step)
        weights = np.array([len(self.pools['Latin',r]) for r in self.ratios],dtype=float)
        ratio = int(rng.choice(self.ratios, p=weights/weights.sum()))
        latin = int(round(batch_size * 0.6))
        assert 0 < latin < batch_size
        ids = list(rng.choice(self.pools['Latin',ratio],latin)) + list(rng.choice(self.pools['Indic',ratio],batch_size-latin))
        rng.shuffle(ids)
        return [self.item(i,True) for i in ids]


def seed_all(seed):
    import torch
    import numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def evaluate(model, samples, post, cfg, device, split, out, batch_size):
    import torch
    from openrec.metrics import build_metric
    from torch.utils.data._utils.collate import default_collate
    metrics = {}
    seconds = 0.0
    count = 0
    model.eval()
    with (out / f'{split}_predictions.jsonl').open('w',encoding='utf-8') as log:
        def consume(ids):
            nonlocal seconds, count
            items = [samples.item(i,False) for i in ids]
            batch = default_collate([x[0] for x in items])
            tensors = [x.to(device) for x in batch]
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                pred = model(tensors[0],data=tensors[1:])
            if device.type == 'cuda': torch.cuda.synchronize()
            seconds += time.perf_counter()-start
            result = post(pred,[t.numpy() for t in batch])
            (gp,gl),(cp,cl) = result
            for j,(_,r) in enumerate(items):
                for key in [r['domain'],r['domain']+'/'+r['script']]:
                    if key not in metrics: metrics[key] = build_metric(copy.deepcopy(cfg['Metric']))
                    metrics[key]([([gp[j]],[gl[j]]),([cp[j]],[cl[j]])])
                cscore,gscore = float(cp[j][1]),float(gp[j][1])
                emit(log,dict(sample_id=r['sample_id'],source=r['source'],script=r['script'],reference=r['transcription'],
                     ctc_text=cp[j][0],gtc_text=gp[j][0],ctc_reference=cl[j][0],gtc_reference=gl[j][0],
                     ctc_score=cscore if math.isfinite(cscore) else None,gtc_score=gscore if math.isfinite(gscore) else None))
                count += 1
        for ratio in range(1,9):
            batch = []
            for i, in samples.db.execute('SELECT i FROM samples WHERE split=? AND ratio=? ORDER BY i',(split,ratio)):
                batch.append(i)
                if len(batch) == batch_size:
                    consume(batch); batch=[]
            if batch: consume(batch)
    result = {k:v.get_metric() for k,v in metrics.items()}
    result['timing'] = dict(images=count,forward_seconds=seconds,images_per_second=count/seconds if seconds else None)
    if split == 'validation':
        result['selection_score'] = (result['Latin']['acc']+result['Indic']['acc'])/2
    write_json(out / f'{split}_metrics.json',result)
    return result


def atomic_torch_save(torch, path, obj):
    temp = path.with_suffix('.partial')
    torch.save(obj,temp)
    temp.replace(path)


def update_batch(model, loss_fn, optimizer, scaler, batch, device):
    """Retry the same update at a lower AMP scale instead of consuming the update budget."""
    import torch
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    force_float32 = False
    for attempt in range(8):
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None: torch.cuda.set_rng_state_all(cuda_rng)
        # Forward updates BatchNorm buffers; restore them when retrying an overflowed batch.
        buffers = {n:b.clone() for n,b in model.named_buffers()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,enabled=scaler.is_enabled() and not force_float32):
            pred = model(batch[0],data=batch[1:])
            losses = loss_fn(pred,batch)
        assert {'ctc_loss','gtc_loss','sdm_loss','moe_loss','loss'} <= losses.keys(), 'Expected training branches inactive.'
        if not all(bool(torch.isfinite(v).all()) for v in losses.values()):
            values = {k:float(v.detach()) for k,v in losses.items()}
            with torch.no_grad():
                for n,b in model.named_buffers(): b.copy_(buffers[n])
            if scaler.is_enabled() and not force_float32:
                print('Nonfinite mixed-precision loss; retrying identical batch in float32:', values, flush=True)
                force_float32 = True
                continue
            raise RuntimeError(f'Nonfinite float32 loss components: {values}')
        scaler.scale(losses['loss']).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=False)
        if torch.isfinite(norm):
            assert model.encoder.pope.patch_embed[0].conv.weight.grad is not None
            scaler.step(optimizer); scaler.update()
            return losses,norm,attempt
        if not scaler.is_enabled():
            raise RuntimeError('Nonfinite gradients in float32 training.')
        with torch.no_grad():
            for n,b in model.named_buffers(): b.copy_(buffers[n])
        scaler.update(new_scale=scaler.get_scale()/2)
    raise RuntimeError('Gradients overflowed after eight AMP retries; disable AMP or inspect the batch.')


def train(cfg, samples, settings, out, frozen, stop_after=None):
    import torch
    from torch.utils.data._utils.collate import default_collate
    from openrec.modeling import build_model
    from openrec.postprocess import build_post_process
    from openrec.losses import build_loss
    seed_all(settings['seed'])
    torch.set_num_threads(settings.get('cpu_threads',4))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if settings['device'] != 'cpu' and torch.cuda.is_available() else 'cpu')
    if settings['device'] == 'cuda': assert device.type == 'cuda', 'CUDA requested but unavailable.'
    if device.type == 'cuda': torch.ones(1,device=device).sum().item()
    post = build_post_process(copy.deepcopy(cfg['PostProcess']),cfg['Global'])
    cfg['Architecture']['Decoder']['out_channels'] = post.get_character_num()
    model = build_model(copy.deepcopy(cfg['Architecture'])).to(device)
    assert not model.encoder.use_se_stem and not model.encoder.use_2d_pos_embed
    assert not any('pos_embed' in n or '.se.' in n or 'res_block' in n for n,_ in model.encoder.pope.named_parameters())
    loss_fn = build_loss(copy.deepcopy(cfg['Loss']))
    decay, no_decay = [],[]
    for n,p in model.named_parameters():
        if p.requires_grad: (no_decay if p.ndim == 1 or n.endswith('.bias') else decay).append(p)
    optimizer = torch.optim.AdamW([dict(params=decay,weight_decay=.05),dict(params=no_decay,weight_decay=0)],lr=settings['lr'])
    steps = settings['max_steps']
    warmup = max(.1,2/steps)  # OneCycle requires at least two warmup steps for tiny smoke budgets.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=settings['lr'],total_steps=steps,pct_start=warmup,cycle_momentum=False)
    scaler = torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and settings['amp'])
    protocol = dict(architecture=cfg['Architecture'],loss=cfg['Loss'],vocab=sha(out/'vocabulary.txt'),
                    manifests=frozen['hashes'],steps=steps,batch=settings['batch_size'],lr=settings['lr'],
                    seed=settings['seed'],amp=settings['amp'],code=settings['code_revision'],
                    runner_sha256=sha(Path(__file__)),eval_every=settings['eval_every'],augmentation_fallback='same_image_unaugmented_logged',
                    initialization='fresh_random_seeded',selection='mean Latin/Indic validation CTC accuracy',
                    scheduler=dict(name='OneCycleLR',warmup_fraction=warmup,weight_decay=.05,bias_1d_decay=0),
                    train_preprocessing=cfg['Train']['dataset']['transforms'],eval_preprocessing=cfg['Eval']['dataset']['transforms'],
                    metric=cfg['Metric'],eval_batch_size=settings['eval_batch_size'])
    fingerprint = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    latest = out/'latest.pth'
    start,best = 0,-1.0
    if latest.exists():
        if not settings['resume']: raise RuntimeError('Run already has checkpoints. Enable RESUME or choose a new RUN_NAME.')
        ckpt = torch.load(latest,map_location=device,weights_only=False)
        assert ckpt['fingerprint'] == fingerprint, 'Resume protocol differs; use a new RUN_NAME.'
        model.load_state_dict(ckpt['state_dict'],strict=True)
        optimizer.load_state_dict(ckpt['optimizer']); scheduler.load_state_dict(ckpt['scheduler']); scaler.load_state_dict(ckpt['scaler'])
        start,best = ckpt['step'],ckpt['best_score']
    elif (out/'initial.pth').exists():
        initial = torch.load(out/'initial.pth',map_location=device,weights_only=False)
        assert initial['fingerprint'] == fingerprint
        model.load_state_dict(initial['state_dict'],strict=True)
    else:
        atomic_torch_save(torch,out/'initial.pth',dict(state_dict=model.state_dict(),fingerprint=fingerprint))
    import yaml
    (out/'resolved_config.yml').write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf-8')
    write_json(out/'protocol.json',dict(protocol,fingerprint=fingerprint,device=str(device),parameters=sum(p.numel() for p in model.parameters())))
    end = min(steps,stop_after) if stop_after else steps
    with (out/'training.jsonl').open('a',encoding='utf-8') as log:
        for step in range(start,end):
            seed_all(settings['seed']+step)
            model.train()
            items = samples.train_batch(step,settings['seed'],settings['batch_size'])
            collated = default_collate([x[0] for x in items])
            # NumPy defaults to int32 on Windows; SMTR cross-entropy requires int64 targets.
            batch = [collated[0].to(device)] + [x.long().to(device) for x in collated[1:]]
            try:
                losses,norm,retries = update_batch(model,loss_fn,optimizer,scaler,batch,device)
            except (RuntimeError, AssertionError) as exc:
                write_json(out/'failed_batch.json',dict(step=step+1,error=str(exc),device=str(device),amp=scaler.is_enabled(),
                    image_shape=list(batch[0].shape),images_finite=bool(torch.isfinite(batch[0]).all()),
                    samples=[dict(sample_id=r['sample_id'],reference=r['transcription'],ratio=r['ratio']) for _,r in items]))
                raise
            scheduler.step()
            record = dict(step=step+1,lr=optimizer.param_groups[0]['lr'],gradient_norm=float(norm),amp_retries=retries,
                          **{k:float(v.detach()) for k,v in losses.items()})
            emit(log,record); log.flush()
            if step == start or (step+1)%50 == 0: print(record,flush=True)
            selected = False
            if (step+1)%settings['eval_every'] == 0 or step+1 == steps:
                result = evaluate(model,samples,post,cfg,device,'validation',out,settings['eval_batch_size'])
                selected = result['selection_score'] > best
                best = max(best,result['selection_score'])
                with (out/'validation_history.jsonl').open('a',encoding='utf-8') as f:
                    emit(f,dict(step=step+1,**result))
            if (step+1)%settings['save_every']==0 or selected or step+1==end or (step+1)%settings['eval_every']==0:
                ckpt = dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(),step=step+1,best_score=best,fingerprint=fingerprint,config=cfg)
                atomic_torch_save(torch,latest,ckpt)
                if selected: atomic_torch_save(torch,out/'best.pth',ckpt)
    if end == steps:
        chosen = torch.load(out/'best.pth',map_location=device,weights_only=False)
        model.load_state_dict(chosen['state_dict'],strict=True)
        result = evaluate(model,samples,post,cfg,device,'validation',out,settings['eval_batch_size'])
        if settings['evaluate_test']: evaluate(model,samples,post,cfg,device,'test',out,settings['eval_batch_size'])
        write_json(out/'completion.json',dict(training_completed=True,run='Run 1 Base',steps=steps,best_step=chosen['step'],
            selection_score=result['selection_score'],split_status=frozen['status'],
            scene_disjointness_certified=frozen['unknown_scene_groups']==0,test_evaluated=settings['evaluate_test'],
            historical_run0_reproduction=False))
    return model


def main(settings):
    work=Path(settings['work']).resolve(); work.mkdir(parents=True,exist_ok=True)
    assert settings['run_name'] and all(c.isalnum() or c in '_-' for c in settings['run_name'])
    out=work/settings['run_name']; out.mkdir(exist_ok=True)
    assert 0 < settings['val_fraction'] < .5 and settings['max_steps'] >= 10
    assert settings['batch_size'] >= 2 and settings['eval_every']>0 and settings['save_every']>0
    run0=Path(settings['run0_results']).resolve()
    for name in ['resolved_config.yml','train_manifest.jsonl','evaluation_manifest.jsonl','mixed_latin_indic_dict.txt','source_lock.json','manifest_hashes.json']:
        assert (run0/name).is_file(),f'Missing Run 0 artifact: {run0/name}'
    repo = source_checkout(work,settings['code_revision'])
    sys.path.insert(0,str(repo)); os.chdir(repo)
    root=Path(settings['data_root']).resolve()
    cfg=build_config(run0,out,settings['seed'])
    ensure_data(run0,root,settings['download_missing_data'])
    images=Images(root)
    try:
        frozen=freeze(run0,out,images,cfg,settings)
        if settings['require_scene_groups'] and frozen['unknown_scene_groups']:
            raise RuntimeError('Source scene IDs missing. Provide GROUP_METADATA or use the explicitly exploratory crop-level protocol.')
        write_json(out/'run_settings.json',settings)
        write_json(out/'source_lock.json',json.loads((run0/'source_lock.json').read_text()))
        shutil.copy2(Path(__file__),out/'run1_pipeline.py')
        import platform, torch, subprocess
        write_json(out/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))
        (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
        samples=Samples(out,images,cfg)
        try:
            if settings.get('mode','train') == 'prepare':
                print('Preparation complete:',out,flush=True)
                return
            train(cfg,samples,settings,out,frozen,stop_after=2 if settings.get('mode')=='smoke' else None)
        finally: samples.db.close()
    finally: images.close()
    write_json(out/'artifact_hashes.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='artifact_hashes.json'})
    shutil.make_archive(str(out),'zip',out)
    print('Run 1 results:',out,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('settings')
    args=parser.parse_args()
    main(json.loads(Path(args.settings).read_text(encoding='utf-8')))
