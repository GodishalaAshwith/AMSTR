"""Offline checks for notebook structure, scoring semantics and overlap queries."""
import ast
import json
import sqlite3
import string
from pathlib import Path

path = Path(__file__).resolve().parents[1] / 'AMSTR_Run0_Reference_Recovery.ipynb'
nb = json.loads(path.read_text(encoding='utf-8'))
assert nb['nbformat'] == 4
assert len({c['id'] for c in nb['cells']}) == len(nb['cells'])
trees = []
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        assert cell['outputs'] == [] and cell['execution_count'] is None
        trees.append(ast.parse(cell['source']))


def function(name, namespace):
    node = next(n for t in trees for n in t.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<notebook>', 'exec'), namespace)
    return namespace[name]


# Independent edit-distance implementation used only by this offline check.
class Distance:
    @staticmethod
    def normalized_distance(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            row = [i]
            for j, y in enumerate(b, 1):
                row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
            prev = row
        return prev[-1] / max(len(a), len(b), 1)


scope = {'metric_flags': {}, 'string': string, 'Levenshtein': Distance}
normal = function('normalized', scope)
summary = function('summarize', scope)
assert normal(' A B ') == 'ab'
assert normal('हिन्दी') == 'हिन्दी'  # No unintended ASCII filtering.
rows = [dict(reference='A B', ctc_reference='AB', gtc_reference='AB', ctc_text='ab', gtc_text='AX')]
out = summary(rows)
assert out['ctc_accuracy_percent'] > 99.99 and out['gtc_accuracy_percent'] == 0
assert out['ctc_strict_raw_percent'] == 0 and out['ctc_altered_reference_count'] == 1
assert abs(out['gtc_ned'] - 0.5) < 0.00001
assert summary([]) == {'count': 0}
scope['metric_flags'] = {'is_filter': True, 'ignore_space': False}
assert normal('AB-12!') == 'ab12'

# One sample assigned to train+eval must count as leakage even without duplicate records.
db = sqlite3.connect(':memory:')
db.execute('CREATE TABLE samples (id TEXT, roles TEXT, pixel_hash TEXT, scene TEXT)')
db.executemany('INSERT INTO samples VALUES (?,?,?,?)', [
    ('indic:1', 'train,evaluation', 'a', None),
    ('crop:1', 'train', 'b', 'same-scene'),
    ('crop:2', 'validation,evaluation', 'c', 'same-scene'),
    ('clean:1', 'train', 'd', 'independent'),
])
def overlaps(key):
    return {r[0] for r in db.execute(f"SELECT {key} FROM samples WHERE {key} IS NOT NULL GROUP BY {key} HAVING MAX(roles LIKE '%train%') AND MAX(roles LIKE '%validation%' OR roles LIKE '%evaluation%')")}
assert overlaps('pixel_hash') == {'a'}
assert overlaps('scene') == {'same-scene'}
db.close()
print('PASS: notebook syntax/metadata, decoder-separated scores, raw-vs-normalized references, Unicode retention, and cross-split overlap detection.')
