"""Offline local-notebook checks; no model/dataset downloads or installations."""
import ast
import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from build_run0_local_notebook import build, make_worker

nb = build()
disk = json.loads((Path(__file__).resolve().parents[1]/'AMSTR_Run0_Local.ipynb').read_text(encoding='utf-8'))
assert nb == disk, 'Regenerate the notebook after changing its builder.'
codes = [c['source'] for c in nb['cells'] if c['cell_type']=='code']
for source in codes: ast.parse(source)
worker = make_worker()
ast.parse(worker)
assert 'google.colab' not in worker and '/content/' not in worker
assert "run(['git'" not in worker
assert 'model.load_state_dict(state, strict=True)' in worker
assert 'checkpoint_local' in worker and 'gdown.download' in worker
namespace = {}
embedded = next(n for n in ast.parse(codes[2]).body if isinstance(n,ast.Assign) and n.targets[0].id=='RUNNER_SOURCE')
exec(compile(ast.Module(body=[embedded],type_ignores=[]),'<embedded>','exec'),namespace)
assert namespace['RUNNER_SOURCE'].strip() == worker.strip()

with tempfile.TemporaryDirectory(prefix='amstr local test ') as temp:
    root = Path(temp)
    ckpt = root/'private checkpoint.pth'
    ckpt.write_bytes(b'fixture')
    with patch.object(Path,'home',return_value=root), patch('builtins.input',return_value=str(ckpt)):
        exec(compile(codes[0],'<settings>','exec'),namespace)
    settings = json.loads(namespace['SETTINGS_FILE'].read_text(encoding='utf-8'))
    assert settings['checkpoint_local'] == str(ckpt.resolve())
    assert settings['work'] == str((root/'amstr_run0_local').resolve())
    assert namespace['OUT'].is_relative_to(root)
    calls = []
    def fake_run(args, **kwargs):
        calls.append((args,kwargs))
        return subprocess.CompletedProcess(args,0,stdout='')
    with patch('subprocess.run',side_effect=fake_run), patch('shutil.which',return_value=None):
        exec(compile(codes[1],'<setup>','exec'),namespace)
    assert any('venv' in cmd and '3.11' in cmd for cmd,_ in calls)
    if namespace['sys'].platform != 'darwin':
        assert any('https://download.pytorch.org/whl/cpu' in cmd for cmd,_ in calls)
    assert any('numpy==1.26.4' in cmd for cmd,_ in calls)
    assert all('shell' not in kw for _,kw in calls)

print('PASS: local notebook and embedded worker compile; no Colab/Git dependency; isolated setup and paths with spaces verified using mocks.')
