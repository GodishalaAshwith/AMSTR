"""Small real-model smoke test: synthetic LMDB, gradients, validation, resume, leakage checks."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run1_pipeline as p


def fixture(base):
    import lmdb
    import yaml
    from PIL import Image
    run0 = base/'run0'; run0.mkdir()
    data = base/'data'; data.mkdir()
    records = []
    for domain in ['Latin','Indic']:
        path = data/domain; path.mkdir()
        env = lmdb.open(str(path),map_size=16*2**20)
        with env.begin(write=True) as txn:
            for i in range(1,25):
                im = Image.new('RGB',(128,32),(i*8,40 if domain=='Latin' else 120,100))
                buf=io.BytesIO(); im.save(buf,format='PNG'); raw=buf.getvalue()
                txn.put(f'image-{i:09d}'.encode(),raw)
                scene=f'{domain}-{i}'
                records.append(dict(sample_id=f'{domain}:{i}',source='Union14M/fixture' if domain=='Latin' else 'IndicSTR12',
                    image_path=f'lmdb://{path.as_posix()}#image-{i:09d}',image_sha256=p.hashlib.sha256(raw).hexdigest(),
                    pixel_sha256=p.hashlib.sha256(im.tobytes()).hexdigest(),source_image_id=scene,
                    transcription='abc' if domain=='Latin' else 'అఆఇ',script='LATIN' if domain=='Latin' else 'TELUGU',
                    original_metadata={'original_split':'test' if i==24 else 'validation' if i>=20 else 'train'}))
            txn.put(b'num-samples',b'24')
        env.close()
    # Hold out one Latin benchmark, and ensure all copies of it stay out of training.
    test = dict(records[23],sample_id='CUTE80:1',source='CUTE80')
    records.append(test)
    vocab=run0/'mixed_latin_indic_dict.txt'; vocab.write_text('\n'.join(list('abcdefghijklmnopqrstuvwxyzఅఆఇ'))+'\n',encoding='utf-8')
    cfg=yaml.safe_load((ROOT/'configs/rec/svtrv2/svtrv2x_tiny_mixed_latin_indic_run2_tier1.yml').read_text())
    (run0/'resolved_config.yml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
    with (run0/'train_manifest.jsonl').open('w',encoding='utf-8') as f:
        for r in records[:-1]: p.emit(f,r)
    with (run0/'evaluation_manifest.jsonl').open('w',encoding='utf-8') as f:
        for r in records[24:]: p.emit(f,r)
    p.write_json(run0/'manifest_hashes.json',{n:p.sha(run0/n) for n in ['train_manifest.jsonl','evaluation_manifest.jsonl']})
    p.write_json(run0/'source_lock.json',{'fixture':'synthetic-local-data-no-download'})
    return run0,data


def main():
    import torch
    torch.set_num_threads(2)
    # Preserve the fixture and evidence under ignored output/ for inspection.
    base=Path(tempfile.mkdtemp(prefix='smoke_',dir=ROOT/'output/run1_validation'))
    run0,data=fixture(base)
    settings=dict(seed=48,split_seed=48,val_fraction=.2,group_metadata='',max_steps=10,
        batch_size=2,eval_batch_size=4,lr=.00065,amp=False,device='cpu',cpu_threads=2,
        resume=True,eval_every=2,save_every=1,evaluate_test=False,code_revision='54d2de5cbdf57e928fec207b0659e54e3afa150a')
    out=base/'resumed'; out.mkdir()
    images=p.Images(data)
    cfg=p.build_config(run0,out,48)
    frozen=p.freeze(run0,out,images,cfg,settings)
    groups={s:{r['group_id'] for r in p.rows(out/f'{s}.jsonl')} for s in ['train','validation','test']}
    assert not groups['train'] & groups['validation'] and not groups['train'] & groups['test']
    assert any(r['sample_id']=='Latin:24' for r in p.rows(out/'test.jsonl'))
    assert p.freeze(run0,out,images,cfg,settings)==frozen
    samples=p.Samples(out,images,cfg)
    p.train(cfg,samples,settings,out,frozen,stop_after=1)
    first=torch.load(out/'latest.pth',weights_only=False)
    assert first['step']==1 and (out/'initial.pth').is_file()
    initial=torch.load(out/'initial.pth',weights_only=False)['state_dict']
    assert not torch.equal(initial['encoder.pope.patch_embed.0.conv.weight'],first['state_dict']['encoder.pope.patch_embed.0.conv.weight'])
    p.train(cfg,samples,settings,out,frozen,stop_after=2)
    second=torch.load(out/'latest.pth',weights_only=False)
    assert second['step']==2 and (out/'best.pth').is_file()
    preds=list(p.rows(out/'validation_predictions.jsonl'))
    assert len({r['sample_id'] for r in preds})==len(preds)==sum(frozen['counts']['validation'].values())
    assert all('ctc_text' in r and 'gtc_text' in r for r in preds)
    changed=dict(settings,lr=.001)
    try: p.train(cfg,samples,changed,out,frozen,stop_after=3)
    except AssertionError as e: assert 'Resume protocol differs' in str(e)
    else: raise AssertionError('Changed resume protocol was accepted')
    # Repeat the two updates without interruption and compare all weights/buffers exactly.
    uninterrupted=base/'uninterrupted'; uninterrupted.mkdir()
    p.shutil.copy2(out/'vocabulary.txt',uninterrupted/'vocabulary.txt')
    p.train(cfg,samples,settings,uninterrupted,frozen,stop_after=2)
    full=torch.load(uninterrupted/'latest.pth',weights_only=False)
    assert all(torch.equal(v,full['state_dict'][k]) for k,v in second['state_dict'].items()), 'Resume changed the trajectory.'
    assert second['scheduler']==full['scheduler']
    # Full-size base encoder accepts every supported resize shape (inference only).
    from openrec.modeling import build_model
    model=build_model(copy.deepcopy(cfg['Architecture'])).eval()
    with torch.inference_mode():
        for w,h in [[64,64],[96,48],[112,40],[128,32],[160,32],[192,32],[224,32],[256,32]]:
            features=model.encoder(torch.zeros(1,3,h,w))
            assert torch.isfinite(features).all()
    samples.db.close(); images.close()
    final_settings=dict(settings,work=str(base),run_name='resumed',run0_results=str(run0),data_root=str(data),
                        require_scene_groups=True,download_missing_data=False,evaluate_test=True,mode='train')
    # Finish the tiny synthetic 10-step budget to exercise completion and export (not real training).
    with patch.object(p,'source_checkout',return_value=ROOT):
        p.main(final_settings)
    completion=json.loads((out/'completion.json').read_text())
    assert completion['training_completed'] and completion['steps']==10
    assert (out/'test_predictions.jsonl').is_file() and out.with_suffix('.zip').is_file()
    with p.zipfile.ZipFile(out.with_suffix('.zip')) as archive:
        assert {'completion.json','best.pth','latest.pth','validation_predictions.jsonl'} <= set(archive.namelist())
    p.write_json(base/'test_report.json',dict(passed=True,training_updates=12,full_training_run=False,
        checks=['full-size model forward/backward','all loss terms','weights updated','validation predictions',
                'best/latest save','strict resume','exact resumed vs uninterrupted weights','resume mismatch rejected',
                'split disjointness','benchmark duplicate quarantine from training','all 8 resize shapes',
                'completion report','locked-model test evaluation','ZIP export']))
    print('PASS. Smoke evidence:',base)


if __name__=='__main__': main()
