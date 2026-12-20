"""Read-only A supplement audit. Run from the common parent of both repositories."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path('llama.cpp/scripts').resolve()))
import audit_m3
import main
import m3
from audit_m3 import require
from m3 import sha


def read(p):
    return json.loads(p.read_bytes())


def audit(d):
    # B is a legacy input slot only. All evidence here belongs to A.
    m3.DATA = m3.B = d
    batch = d/'results/A/m3-A01-017.json'
    retest = d/'results/A/retest.json'
    selection = d/'selection.json'
    source = read(d/'inputs/source.json')
    require(source['eval_sha256'] == sha(d/'inputs/eval.txt'), 'corpus')
    require(source['manifest_sha256'] == sha(d/'models.csv') == read(batch)['manifest_sha256'], 'manifest')
    require(read(retest)['selection_sha256'] == sha(selection), 'selection binding')
    x = read(selection)
    result = main.run(batch, d/'review.json')
    for key, value in result.items():
        require(value == x['engine_scope' if key == 'scope' else key], key)
    require(x['scope'] == 'A-supplement', 'scope')
    models = {r['quant']:r for r in m3.table(d/'models.csv','models.csv')}
    quality = m3.quality(d/'quality.csv',models)
    ids = None
    for q, r in quality.items():
        rid = r['run_id']
        p = d/'raw'/rid
        cmd = read(p/'command.json')
        require(cmd['model_sha256'] == r['model_sha256'] and cmd['eval_sha256'] == r['text_sha256'], rid)
        args = cmd['argv']
        require(Path(args[2]).name == models[q]['filename'] and args[5:] == ['-c','512','-ngl','99'], rid)
        require(read(p/'diagnostic.json')['verbose'] == args+['-v'], rid)
        require(read(p/'exit.json') == dict(code=0,log_sha256=sha(p/'ppl.log')), rid)
        seq = read(p/'ids.json')
        require(ids is None or seq == ids, rid+' tokens')
        ids = seq
        review = read(d/'review.json')['runs'][rid]
        require(len(seq) == review['tokens'] and len(seq)//512 == review['blocks'],rid)
        for name in ['ppl.log','verbose.log']:
            t = (p/name).read_text(encoding='utf8')
            require(f"over {len(seq)//512} chunks, n_ctx=512" in t and f"[{len(seq)//512}]" in t,rid)
            require(re.findall(r'Final estimate: PPL = ([0-9.]+)',t) == [r['ppl']],rid)
            if name == 'verbose.log':
                require('RTX 4060' in t and 'offloaded 29/29' in t,rid)
        print(rid,q,len(seq),r['ppl'],'OK')
    audit_m3.audit(retest)
    a,b = read(retest)['runs']
    pick = next(r for r in x['rows'] if r['run_id']==x['screening']['selected'])
    require(b['model_sha256']==pick['model_sha256'] and b['ngl']==pick['ngl']==99,'candidate')
    require(a['quant']=='Q4_K_M' and a['experiment']=='A3','baseline')
    for r in x['rows']+[a,b]:
        p = d/'raw'/r['run_id']
        require(0 < r['vram_delta_mib'] < 4096 and read(p/'model.json')==models[r['quant']],str(p))
        if r['experiment']=='A3':
            probe = m3.runner.check_offload((p/'probe.log').read_text(encoding='utf8'))
            require(probe==read(p/'probe-offload.json') and set(probe['layers'])=={'29/29'},str(p))
    def times(r):
        return [v/1e6 for v in read(d/'raw'/r['run_id']/'pg.json')[0]['samples_ns']]
    require(read(d/'verified.json') == dict(default_ms=times(a),candidate_ms=times(b),
            speedup=a['pg_ms']/b['pg_ms'],candidate_prediction_ms=pick['predicted_ms'],
            candidate_ape_pct=abs(pick['predicted_ms']/b['pg_ms']-1)*100),'retest metrics')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',type=Path)
    parser.add_argument('--original',type=Path)
    args = parser.parse_args()
    root = args.package
    with (root/'hashes.csv').open(encoding='utf8',newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==len({r['path'] for r in rows}), 'duplicate paths')
    require({r['path'] for r in rows} == {p.relative_to(root).as_posix() for p in root.rglob('*')
            if p.is_file() and p != root/'hashes.csv'}, 'file set')
    for r in rows:
        require(sha(root/r['path'])==r['public_sha256'],r['path'])
        if args.original and r['original_sha256']:
            require(sha(args.original/r['path'])==r['original_sha256'],r['path'])
    # Use committed contract templates without duplicating them in the package.
    table = m3.table
    def contract_table(path, template):
        saved = m3.DATA
        try:
            m3.DATA = Path('qwen3-course-data')
            return table(path,template)
        finally:
            m3.DATA = saved
    m3.table = contract_table
    if args.original:
        audit(args.original)
    audit(root)
    print('OK',len(rows),'public digests')
