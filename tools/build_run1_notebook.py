"""Generate a self-contained local Run 1 notebook, including its runner."""
import json
from pathlib import Path
import textwrap

from build_run0_local_notebook import build as run0_notebook


def build():
    cells=[]
    def md(s): cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip()+'\n'))
    def code(s): cells.append(dict(cell_type='code',metadata={},source=textwrap.dedent(s).strip()+'\n',execution_count=None,outputs=[]))
    md('''
    # AMSTR Run 1 — Base model, local training

    This is **Run 1 in the AMSTR experiment plan**, not the historical folder named Run 1.
    The original stem is enabled, SE is off, and both stem positional-embedding switches are off.
    JM, four-expert top-1 MoE, SDM, RCTC and SMTR remain enabled. Training starts with fresh seeded
    weights, because the recovered Tier 1 checkpoint has already seen the Indic holdouts.

    Open in VS Code/Jupyter, select your existing Python kernel, edit the settings, then Run all.
    Setup installs an isolated Python 3.11 environment. You do not switch kernels. Point
    `RUN0_RESULTS` at your **completed Run 0 result folder**, not a checkpoint file. No `best.pth`
    download is needed for this run. Existing data are reused; missing data download inside this notebook
    at the Run 0 locked revisions. The notebook embeds all training code; no helper downloads are needed.

    **Run 0 reconciliation (user-provided evidence, 8 December 2026):** readable manifests had no
    exclusions. `CUTE80:000000235` has only `à`, outside the vocabulary. Indic IDs 1669, 2665, 8137 and
    8922 have supported-character lengths 26, 31, 30 and 26, exceeding 25. This explains the evaluated
    counts of 932 Latin and 23,906 Indic. Historical sample replacement is a possible explanation for
    the old totals, not a verified exact replay. Original code/vocabulary/data provenance remains unresolved.

    **New protocol:** retain the ordered Run 0 vocabulary and 25-code-point limit; reject entire labels
    containing unsupported symbols (never silently change the reference). Group known scene IDs and
    identical pixel hashes transitively before splitting. Protect CUTE80/SVTP and upstream Indic test
    groups as test; preserve upstream Indic validation groups. Allocate 2% of remaining groups to
    validation by a seeded hash. Conflicting duplicate labels quarantine their whole group.
    This changes the historical protocol and is not directly comparable to Run 0's in-sample Indic scores.

    Missing scene IDs mean **exploratory crop-grouped validation**, not certified unseen-scene accuracy.
    Set `REQUIRE_SCENE_GROUPS=True` to require complete scene metadata before any training. Known scene
    grouping is still enforced when this is False. The inherited vocabulary was built using the older
    pooled data, so this is also a fixed-vocabulary experiment, not a vocabulary-leakage-free benchmark.

    Default budget: 10,000 updates, batch 16 (~60/40 Latin/Indic), AdamW, LR 0.00065,
    OneCycle 10% warmup, clip 5. Change the budget before starting and keep it fixed across Runs 1–4.
    Checkpoint selection uses the mean of Latin and Indic validation CTC accuracies. Test evaluation
    is off by default; enable only when ready to inspect a locked model. This pilot recipe deliberately
    establishes a new matched protocol instead of claiming the old three-epoch schedule was recovered.
    ''')
    code('''
    from pathlib import Path
    import os, sys, subprocess, json, shutil

    # Put all new outputs under your current project directory.
    WORK = (Path.cwd() / 'amstr_run1_local').resolve()
    RUN0_RESULTS = ''  # e.g. r'C:/Users/Dell/Ash/amstr_run0_local/results_20261208T163726Z_c49ff3'
    DATA_ROOT = ''     # Empty: the 'data' folder next to your Run 0 results; override if moved separately.
    RUN_NAME = 'run1_base_seed48'  # Same name resumes. Use a new name for a changed experiment.
    MODE = 'train'                # 'prepare', 'smoke' (two updates), or 'train'
    RESUME = True
    DEVICE = 'auto'               # 'auto', 'cpu', 'cuda'
    BATCH_SIZE = 16
    EVAL_BATCH_SIZE = 32
    MAX_STEPS = 10000
    EVAL_EVERY = 1000
    SAVE_EVERY = 100
    LEARNING_RATE = 0.00065
    USE_AMP = True
    SEED = 48
    SPLIT_SEED = 48
    VAL_FRACTION = 0.02
    DOWNLOAD_MISSING_DATA = True
    EVALUATE_TEST = False
    REQUIRE_SCENE_GROUPS = False
    GROUP_METADATA = ''  # Optional JSONL: sample_id, source_image_id (globally unique scene ID).
    TORCH_VERSION = '2.5.1'
    TORCHVISION_VERSION = '0.20.1'
    TORCH_INDEX_URL = ''  # Auto CPU/CUDA 12.1. Override with matched versions for newer GPUs.
    CODE_REVISION = '54d2de5cbdf57e928fec207b0659e54e3afa150a'

    if not RUN0_RESULTS:
        RUN0_RESULTS = input('Completed Run 0 results folder: ').strip().strip('"')
    RUN0_RESULTS = Path(RUN0_RESULTS).expanduser().resolve()
    assert RUN0_RESULTS.is_dir(), 'Supply the folder containing completion.json and train_manifest.jsonl.'
    DATA_ROOT = Path(DATA_ROOT).expanduser().resolve() if DATA_ROOT else RUN0_RESULTS.parent/'data'
    if GROUP_METADATA: GROUP_METADATA = str(Path(GROUP_METADATA).expanduser().resolve())
    assert MODE in ['prepare','smoke','train'] and DEVICE in ['auto','cpu','cuda']
    assert MAX_STEPS >= 10 and BATCH_SIZE >= 2 and EVAL_BATCH_SIZE >= 1
    WORK.mkdir(parents=True,exist_ok=True)
    OUT = WORK/RUN_NAME
    settings = dict(work=str(WORK),run0_results=str(RUN0_RESULTS),data_root=str(DATA_ROOT),run_name=RUN_NAME,
        mode=MODE,resume=RESUME,device=DEVICE,batch_size=BATCH_SIZE,eval_batch_size=EVAL_BATCH_SIZE,
        max_steps=MAX_STEPS,eval_every=EVAL_EVERY,save_every=SAVE_EVERY,lr=LEARNING_RATE,amp=USE_AMP,
        seed=SEED,split_seed=SPLIT_SEED,val_fraction=VAL_FRACTION,download_missing_data=DOWNLOAD_MISSING_DATA,
        evaluate_test=EVALUATE_TEST,require_scene_groups=REQUIRE_SCENE_GROUPS,group_metadata=GROUP_METADATA,
        code_revision=CODE_REVISION,cpu_threads=4)
    SETTINGS_FILE=WORK/'run1_settings.json'
    SETTINGS_FILE.write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print('Run 0 input:',RUN0_RESULTS,'\\nData cache:',DATA_ROOT,'\\nRun 1 output:',OUT)
    ''')
    md('''
    ## Isolated setup
    Uses the same dependency versions as the Run 0 notebook. Existing installs are reused. Downloads
    happen here, including a 64-bit Python on Windows. A working NVIDIA driver is required for CUDA;
    CPU works without one. Large datasets remain in `DATA_ROOT` instead of being copied to each run.
    ''')
    setup=[c['source'] for c in run0_notebook()['cells'] if c['cell_type']=='code'][1]
    setup=setup.replace("run(uv+['venv','--python','3.11','--seed',venv],env=runtime_env)",
        "python_spec = 'cpython-3.11.9-windows-x86_64-none' if os.name=='nt' else '3.11'\n    run(uv+['venv','--python',python_spec,'--seed',venv],env=runtime_env)")
    code(setup)
    md('''
    ## Embedded data preparation and trainer
    The next cell writes the self-contained runner. `frozen.json` marks successfully completed split
    preparation; partial preparation is rebuilt after interruption. Changes to split settings require
    a new run name. Resume checks model, vocabulary, manifests, seed, budget, optimizer recipe and runner
    identity. No Run 0 weights are loaded. Keep `initial.pth` as the common initialization reference
    for later matched ablations (copy shared tensors explicitly when adding new modules).

    Validation retains each sample ID exactly once. If training augmentation changes a crop's aspect
    ratio beyond the resize check, the same image is retried without augmentation and the fallback is
    logged. Other unexpected failures stop the run instead of substituting another image.
    `training.jsonl`, `validation_history.jsonl`, raw predictions,
    `best.pth`, `latest.pth`, configuration, source versions and hashes are written under the output path.
    ''')
    runner=(Path(__file__).parent/'run1_pipeline.py').read_text(encoding='utf-8')
    assert "'''" not in runner
    code("RUNNER_SOURCE = r'''\n"+runner+"\n'''\nRUNNER=WORK/'run1_pipeline.py'\nRUNNER.write_text(RUNNER_SOURCE,encoding='utf-8')\ncompile(RUNNER_SOURCE,str(RUNNER),'exec')")
    md('''
    ## Execute
    `train` performs the configured training; `smoke` stops after update 2 and can subsequently resume
    with `MODE='train'`. A smoke run is not a completed experiment. Interrupting terminates the worker;
    resume starts at the last atomic checkpoint. The per-step sampler and augmentation seed make resume
    reproducible on the same hardware/runtime. The execution log is retained even if the worker fails.
    ''')
    code('''
    worker_env=os.environ.copy()
    worker_env.pop('PYTHONPATH',None)
    worker_env['PYTHONIOENCODING']='utf-8'
    worker_env['PYTHONUNBUFFERED']='1'
    worker_env['HF_HOME']=str(WORK/'hf_cache')
    worker_env['HF_HUB_DISABLE_SYMLINKS_WARNING']='1'
    LOG=WORK/(RUN_NAME+'_execution.log')
    process=subprocess.Popen([str(PYTHON),'-u',str(RUNNER),str(SETTINGS_FILE)],cwd=WORK,env=worker_env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    try:
        with LOG.open('a',encoding='utf-8') as log:
            for message in process.stdout:
                print(message,end=''); log.write(message); log.flush()
        status=process.wait()
    except BaseException:
        process.terminate()
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired: process.kill(); process.wait()
        raise
    finally:
        process.stdout.close()
    if status: raise RuntimeError(f'Run 1 failed; inspect {LOG}.')
    print('Finished mode:',MODE,'Results:',OUT)
    ''')
    md('''
    ## View results and export
    The ZIP is local; no Google Drive mount is needed. `best.pth` is validation-selected, while
    `latest.pth` includes optimizer/scheduler/scaler state for resume. Evaluated test data must not be
    used to tune this run. Missing scene grouping remains a qualification on any reported accuracy.
    ''')
    code('''
    import hashlib
    from IPython.display import display, JSON
    for name in ['frozen.json','completion.json','validation_metrics.json']:
        if (OUT/name).exists():
            print(name); display(JSON(json.loads((OUT/name).read_text(encoding='utf-8'))))
    if MODE!='prepare':
        shutil.copy2(LOG,OUT/'execution.log')
        def file_sha(path):
            h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
            return h.hexdigest()
        (OUT/'artifact_hashes.json').write_text(json.dumps({p.name:file_sha(p) for p in OUT.iterdir()
            if p.is_file() and p.name!='artifact_hashes.json'},indent=2),encoding='utf-8')
        print('ZIP:',shutil.make_archive(str(OUT),'zip',OUT))
    print('Folder:',OUT)
    # Windows: uncomment to open your results folder.
    # os.startfile(str(OUT))
    ''')
    for i,c in enumerate(cells): c['id']=f'run1-{i:02d}'
    return dict(cells=cells,nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':dict(display_name='Python 3',language='python',name='python3'), 'language_info':dict(name='python')})


if __name__=='__main__':
    target=Path(__file__).resolve().parents[1]/'AMSTR_Run1_Local.ipynb'
    target.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(target)
