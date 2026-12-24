"""Generate a standalone local notebook using the shared Run 0 audit/evaluation code."""
import json
import textwrap
from pathlib import Path

from build_run0_notebook import cells as original_cells


def replace_once(source, old, new):
    assert source.count(old) == 1, old[:120]
    return source.replace(old, new, 1)


def make_worker():
    codes = [c['source'] for c in original_cells if c['cell_type'] == 'code']
    helpers = codes[0][codes[0].index('def run('):codes[0].index('assert (3, 10)')]
    preamble = textwrap.dedent('''
        from pathlib import Path
        import sys, os, subprocess, json, hashlib, shutil, datetime, platform
        import urllib.request, zipfile
        settings = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
        WORK = Path(settings['work']).resolve()
        OUT = Path(settings['out']).resolve()
        OUT.mkdir(parents=True, exist_ok=False)
        (WORK/'last_run.json').write_text(json.dumps({'out':str(OUT)}),encoding='utf-8')
        ORIGINAL_CODE_REVISION = settings['original_code_revision']
        CODE_REVISION = settings['code_revision']
        REVISION = ORIGINAL_CODE_REVISION or CODE_REVISION
        assert len(REVISION) == 40 and all(c in '0123456789abcdef' for c in REVISION), 'Use a full Git commit SHA.'
        DOWNLOAD_TRAINING_DATA = settings['download_training_data']
        SEED = settings['seed']
        BATCH_SIZE = settings['batch_size']
        CHECKPOINT_URL = settings['checkpoint_url']
        CHECKPOINT_LOCAL = settings['checkpoint_local']
        VOCAB_DRIVE = settings['vocab_local']  # Shared downstream name; this is a local path.
        VOCAB_URL = settings['vocab_url']
        CONFIG_URL = settings['config_url']
        GROUP_METADATA_URL = settings['group_metadata_url']
        DATA_REVISIONS = settings['data_revisions']
        PERSIST_TO_DRIVE = False
    ''') + helpers + textwrap.dedent('''
        import numpy as np, torch, torchvision
        assert np.__version__ == '1.26.4'
        # Download the exact commit archive; no Git installation or existing checkout is needed.
        source_zip = WORK / ('source_' + REVISION + '.zip')
        if not source_zip.exists():
            temp = source_zip.with_suffix('.partial')
            urllib.request.urlretrieve('https://codeload.github.com/GodishalaAshwith/AMSTR/zip/'+REVISION, temp)
            temp.replace(source_zip)
        unpack = WORK / 'source'
        unpack.mkdir(exist_ok=True)
        with zipfile.ZipFile(source_zip) as z:
            roots = {n.split('/')[0] for n in z.namelist()}
            assert len(roots) == 1
            REPO = unpack / next(iter(roots))
            for info in z.infolist():
                dest = (unpack / info.filename).resolve()
                assert dest.is_relative_to(unpack.resolve()), 'Unsafe archive path.'
                if info.is_dir():
                    dest.mkdir(parents=True,exist_ok=True)
                else:
                    data = z.read(info)
                    if dest.exists():
                        assert hashlib.sha256(dest.read_bytes()).digest() == hashlib.sha256(data).digest(), 'Cached source modified: '+str(dest)
                    else:
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        dest.write_bytes(data)
        os.chdir(REPO)
        sys.path.insert(0,str(REPO))
        save('environment.json', {'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
            'torchvision':torchvision.__version__,'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
            'seed':SEED,'code_revision':REVISION,'original_code_revision':ORIGINAL_CODE_REVISION or None,
            'source_archive_sha256':sha(source_zip)})
        (OUT/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    ''')
    checkpoint = replace_once(codes[1], "if not CHECKPOINT_URL or VOCAB_DRIVE or PERSIST_TO_DRIVE:\n    from google.colab import drive\n    drive.mount('/content/drive')\n", '')
    checkpoint = checkpoint.replace('CHECKPOINT_DRIVE', 'CHECKPOINT_LOCAL')
    checkpoint = replace_once(checkpoint, "    urllib.request.urlretrieve(url, tmp)", '''    if 'drive.google.com/' in url:
        import gdown
        result = gdown.download(url=url, output=str(tmp), fuzzy=True, quiet=False)
        if result is None: raise RuntimeError('Drive download failed. Use a synced local file for a private checkpoint.')
    else:
        urllib.request.urlretrieve(url, tmp)''')
    conversion = replace_once(codes[3], 'map_size=64*2**30', "map_size=max(512*2**20, 8*sum(p.stat().st_size for p in (DATA/'indic_raw').rglob('*.parquet')))")
    loading = replace_once(codes[5], "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')", '''requested_device = settings['device']
assert requested_device in ['auto','cpu','cuda']
if requested_device == 'cuda' and not torch.cuda.is_available():
    raise RuntimeError('CUDA requested but unavailable. Check the GPU driver/build, or set DEVICE="cpu".')
device = torch.device('cuda' if requested_device != 'cpu' and torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    torch.ones(1, device=device).sum().item()  # Fail early for unsupported GPU/driver combinations.
save('device.json', {'requested':requested_device,'selected':str(device)})''')
    loading = replace_once(loading, "run(['git','archive','--format=zip','--output='+str(OUT/'source.zip'),REVISION])", "shutil.copy2(source_zip,OUT/'source.zip')")
    exporting = codes[8]
    start = exporting.index('if PERSIST_TO_DRIVE:\n')
    end = exporting.index('print(json.dumps(report,indent=2))', start)
    exporting = exporting[:start] + exporting[end:]
    exporting = exporting[:exporting.index('# Optional browser download')]
    exporting = replace_once(exporting, 'db.close()', "shutil.copy2(Path(__file__), OUT/'run0_local_runner.py')\ndb.close()")
    sections = [preamble,checkpoint,codes[2],conversion,codes[4],loading,codes[6],codes[7],exporting]
    return '\n\n'.join(f"print('\\n--- Run 0 stage {i+1}/{len(sections)} ---', flush=True)\n"+s for i,s in enumerate(sections))


def build():
    cells = []
    def md(source):
        cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(source).strip()+'\n'))
    def code(source):
        cells.append(dict(cell_type='code',metadata={},source=textwrap.dedent(source).strip()+'\n',execution_count=None,outputs=[]))
    md('''
    # AMSTR Run 0 — Local execution

    Open in **Jupyter or VS Code** on Windows, Linux or macOS. Edit the settings below and **Run all**.
    This notebook downloads Python 3.11, installs an isolated environment, downloads source and datasets,
    then runs the same Run 0 recovery/audit/evaluation as the Colab notebook. No Git, CUDA toolkit,
    manual package installation or helper-file download is needed. You need a running Python notebook
    kernel with pip and internet access; the kernel can be Python 3.14 because evaluation runs separately.
    NVIDIA acceleration requires a working system driver. CPU execution is supported but slower;
    Apple/AMD machines use CPU in this version.

    From the repository root or `Running`, the notebook detects `Running/checkpoints/run0/best.pth`
    and stores downloads and results in `Running/amstr_run0_local`. For other layouts,
    set `CHECKPOINT_LOCAL` to your existing/synced `best.pth`, or set `CHECKPOINT_URL`
    to a direct HTTPS download or accessible Google Drive file link. The notebook downloads URLs itself.
    Colab's private Drive mount is unavailable locally: a restricted Drive link cannot be downloaded
    anonymously. Use your Drive desktop mount for that file; no sharing change is required.
    Its confirmed Drive location is `MyDrive/svtrv2x_checkpoints/mixed_latin_indic_tiny_run2_tier1/best.pth`.

    The default full training audit downloads millions of crops and needs substantial disk and time.
    Set `DOWNLOAD_TRAINING_DATA=False` for an explicitly incomplete evaluation-only audit.
    All caches, the isolated environment, logs and output ZIPs stay under `WORK`.
    Changing settings requires rerunning from the settings cell; interrupted runs retain partial logs.

    Implementation follows [Run 0](https://chatgpt.com/space/page_56cfc0f1ee588191b3254e298b3106d8).
    Original Indic train/evaluation overlap and Latin validation/evaluation overlap remain disclosed.
    Predictions, exclusions, manifests, hashes and completion blockers use the same protocol as the
    Colab version. Missing historical provenance is not treated as a completed controlled-training setup.
    ''')
    code('''
    from pathlib import Path
    import sys, os, json, subprocess, shutil, datetime, uuid

    RUNNING = Path.cwd() / 'Running' if (Path.cwd() / 'Running').is_dir() else Path.cwd()
    checkpoint = RUNNING / 'checkpoints' / 'run0' / 'best.pth'
    WORK = ((RUNNING if checkpoint.is_file() else Path.home()) / 'amstr_run0_local').resolve()
    CHECKPOINT_LOCAL = str(checkpoint) if checkpoint.is_file() else ''
    CHECKPOINT_URL = ''    # Direct HTTPS URL or accessible Google Drive file link.
    DEVICE = 'auto'        # 'auto', 'cuda', 'cpu'
    BATCH_SIZE = 16        # Reduce if GPU memory is limited.
    DOWNLOAD_TRAINING_DATA = True
    VOCAB_LOCAL = ''       # Optional original ordered dictionary path.
    VOCAB_URL = ''
    CONFIG_URL = ''
    GROUP_METADATA_URL = ''
    ORIGINAL_CODE_REVISION = ''
    CODE_REVISION = '54d2de5cbdf57e928fec207b0659e54e3afa150a'
    DATA_REVISIONS = {'topdu/OpenOCR-Data':None, 'darknight054/indicstr12-crops':None}
    SEED = 48
    # Matched legacy pair; override together for a GPU requiring a newer PyTorch build.
    TORCH_VERSION = '2.5.1'
    TORCHVISION_VERSION = '0.20.1'
    TORCH_INDEX_URL = ''   # Empty: CPU wheels, or CUDA 12.1 when nvidia-smi finds a GPU.

    if not CHECKPOINT_LOCAL and not CHECKPOINT_URL:
        value = input('Checkpoint local path or HTTPS/Google Drive file URL: ').strip().strip('"')
        if value.startswith('https://'): CHECKPOINT_URL = value
        else: CHECKPOINT_LOCAL = value
    if CHECKPOINT_LOCAL:
        CHECKPOINT_LOCAL = str(Path(CHECKPOINT_LOCAL).expanduser().resolve())
        assert Path(CHECKPOINT_LOCAL).is_file(), 'Checkpoint path does not exist.'
    else:
        assert CHECKPOINT_URL.startswith('https://'), 'Supply a checkpoint path or HTTPS URL.'
    if VOCAB_LOCAL:
        VOCAB_LOCAL = str(Path(VOCAB_LOCAL).expanduser().resolve())
        assert Path(VOCAB_LOCAL).is_file()
    assert DEVICE in ['auto','cpu','cuda'] and isinstance(BATCH_SIZE,int) and BATCH_SIZE > 0
    WORK.mkdir(parents=True,exist_ok=True)
    OUT = WORK / ('results_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
    settings = dict(work=str(WORK),out=str(OUT),checkpoint_local=CHECKPOINT_LOCAL,checkpoint_url=CHECKPOINT_URL,
                    device=DEVICE,batch_size=BATCH_SIZE,download_training_data=DOWNLOAD_TRAINING_DATA,
                    vocab_local=VOCAB_LOCAL,vocab_url=VOCAB_URL,config_url=CONFIG_URL,group_metadata_url=GROUP_METADATA_URL,
                    original_code_revision=ORIGINAL_CODE_REVISION,code_revision=CODE_REVISION,data_revisions=DATA_REVISIONS,seed=SEED)
    SETTINGS_FILE = WORK / (OUT.name+'_settings.json')
    SETTINGS_FILE.write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print('Work directory:',WORK, '\\nOutput directory:',OUT)
    ''')
    md('''
    ## Install the isolated runtime
    [uv manages Python downloads](https://docs.astral.sh/uv/guides/install-python/); the notebook kernel
    is not changed. The default matched torch/torchvision wheels follow the
    [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/).
    No kernel restart is required. If a corporate network requires a proxy, configure it in the
    notebook's environment before this cell. Installation errors are surfaced rather than ignored.
    ''')
    code('''
    def run(args, **kwargs):
        subprocess.run([str(a) for a in args],check=True,**kwargs)
    bootstrap = WORK / 'bootstrap'
    if not (bootstrap/'uv').exists():
        run([sys.executable,'-m','pip','install','--target',bootstrap,'uv==0.9.13'])
    runtime_env = os.environ.copy()
    runtime_env['PYTHONPATH'] = str(bootstrap)
    runtime_env['UV_PYTHON_INSTALL_DIR'] = str(WORK/'python')
    runtime_env['UV_CACHE_DIR'] = str(WORK/'uv_cache')
    uv = [sys.executable,'-m','uv']
    venv = WORK / '.venv'
    PYTHON = venv / ('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not PYTHON.exists():
        run(uv+['venv','--python','3.11','--seed',venv],env=runtime_env)
    has_nvidia = False
    if shutil.which('nvidia-smi'):
        probe = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True)
        has_nvidia = probe.returncode == 0 and bool(probe.stdout.strip())
        if has_nvidia: print('NVIDIA GPU:',probe.stdout.strip())
    selected_index = TORCH_INDEX_URL
    if not selected_index and sys.platform != 'darwin':
        selected_index = 'https://download.pytorch.org/whl/' + ('cu121' if DEVICE!='cpu' and has_nvidia else 'cpu')
    args = uv+['pip','install','--python',PYTHON,f'torch=={TORCH_VERSION}',f'torchvision=={TORCHVISION_VERSION}']
    if selected_index: args += ['--index-url',selected_index]
    run(args,env=runtime_env)
    run(uv+['pip','install','--python',PYTHON,'numpy==1.26.4','opencv-python-headless==4.10.0.84',
            'lmdb==1.5.1','PyYAML==6.0.2','rapidfuzz==3.10.1','Pillow==11.0.0','tqdm==4.67.1',
            'huggingface_hub==0.27.1','pyarrow==18.1.0','timm==1.0.12','einops==0.8.0','gdown==5.2.0'],env=runtime_env)
    run([PYTHON,'-c','import torch,torchvision,numpy,lmdb; print("Ready:",torch.__version__,torchvision.__version__,"CUDA:",torch.cuda.is_available())'])
    ''')
    md('''
    ## Prepare the embedded evaluator
    This cell writes the full evaluator from notebook content. No local repository scripts are needed.
    It downloads the pinned source archive, loads weights strictly, freezes manifests, checks duplicates
    and Unicode coverage, evaluates CTC/SMTR separately, and exports the comparison report.
    The evaluator is visible below and also saved as `run0_local_runner.py` for inspection.
    ''')
    worker = make_worker()
    assert "'''" not in worker
    code("RUNNER_SOURCE = r'''\n" + worker + "\n'''\nRUNNER = WORK / 'run0_local_runner.py'\nRUNNER.write_text(RUNNER_SOURCE,encoding='utf-8')\ncompile(RUNNER_SOURCE,str(RUNNER),'exec')\nprint('Evaluator prepared:',RUNNER)")
    md('''
    ## Run the audit and replay
    Progress streams below and is saved in `run0_execution.log`. Interrupting this cell terminates
    the evaluator. A failed run keeps its logs and partial artifacts; rerun settings to create a fresh
    result directory. Datasets and installed packages remain cached.
    ''')
    code('''
    worker_env = os.environ.copy()
    worker_env.pop('PYTHONPATH',None)
    worker_env['PYTHONIOENCODING'] = 'utf-8'
    worker_env['PYTHONUNBUFFERED'] = '1'
    worker_env['HF_HOME'] = str(WORK/'hf_cache')
    worker_env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
    LOG = WORK / (OUT.name+'_execution.log')
    process = subprocess.Popen([str(PYTHON),'-u',str(RUNNER),str(SETTINGS_FILE)],cwd=WORK,env=worker_env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    try:
        with LOG.open('w',encoding='utf-8') as log:
            for message in process.stdout:
                print(message,end=''); log.write(message); log.flush()
        status = process.wait()
    except BaseException:
        process.terminate()
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        raise
    finally:
        process.stdout.close()
    if OUT.exists(): shutil.copy2(LOG,OUT/'run0_execution.log')
    if status:
        raise RuntimeError(f'Run 0 failed (exit {status}). Inspect {LOG}; no success is claimed.')
    print('Completed:',OUT)
    ''')
    code('''
    from IPython.display import display, JSON
    import hashlib
    report = json.loads((OUT/'completion.json').read_text(encoding='utf-8'))
    display(JSON(report))
    # Refresh the ZIP to include the final execution log and exact embedded evaluator.
    def file_sha(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
        return h.hexdigest()
    (OUT/'artifact_hashes.json').write_text(json.dumps({p.name:file_sha(p) for p in OUT.iterdir()
        if p.is_file() and p.name!='artifact_hashes.json'},indent=2),encoding='utf-8')
    archive = shutil.make_archive(str(OUT),'zip',OUT)
    print('Results:',OUT)
    print('ZIP:',archive)
    print('Full Run 0 complete:',report['run0_complete'])
    print('Ready for controlled training:',report['ready_for_controlled_training'])
    ''')
    nb = dict(cells=cells,nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    for i,c in enumerate(cells): c['id']=f'run0-local-{i:02d}'
    return nb


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'AMSTR_Run0_Local.ipynb'
    path.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(path)
