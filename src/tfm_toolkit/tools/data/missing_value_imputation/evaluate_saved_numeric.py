"""Bounded CPU recheck of one saved numeric pilot pair without loading models."""
import argparse
import json
from pathlib import Path
import resource

if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))

import numpy as np
from .metrics import columnwise_nrmse
from .numeric_benchmark import file_sha256


def evaluate(data_root, run_root, pair):
    manifest_path = Path(__file__).with_name('missbench_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    valid = {d['name']+'/'+p['code'] for d in manifest['datasets'] for p in manifest['patterns']}
    if pair not in valid:
        raise ValueError('Pair is outside the frozen manifest')
    dataset, pattern = pair.split('/')
    run = json.loads((run_root / 'run.json').read_text())
    if run['manifest_sha256'] != file_sha256(manifest_path):
        raise ValueError('Run manifest differs from the pinned manifest')
    directory = data_root / 'openml' / dataset / (pattern + '_0.4')
    paths = [directory / name for name in ('missing.npy','true.npy')]
    hashes = {path.name:file_sha256(path) for path in paths}
    missing, truth = [np.load(path,allow_pickle=False) for path in paths]
    mask = np.isnan(missing)
    if missing.shape != truth.shape or not np.isfinite(truth).all() or not np.array_equal(missing[~mask],truth[~mask]):
        raise ValueError('Invalid paired inputs')
    rows = [json.loads(line) for line in (run_root/'records.jsonl').read_text().splitlines()]
    rows = [row for row in rows if row['pair'] == pair]
    if {r['repeat'] for r in rows} != set(range(run['repeats']+1)) or len(rows) != run['repeats']+1:
        raise ValueError('Incomplete/duplicate pilot repeat records')
    verified = []
    for row in rows:
        if row['status'] != 'ok':
            raise ValueError(f"Failed pilot repeat {row['repeat']}: {row.get('error')}")
        if row['input_sha256'] != hashes:
            raise ValueError('Saved input hashes differ')
        prediction = np.load(run_root/dataset/pattern/f"prediction-{row['repeat']}.npy",allow_pickle=False)
        if (prediction.shape != truth.shape or not np.isfinite(prediction).all()
                or not np.array_equal(prediction[~mask],missing[~mask])):
            raise ValueError('Prediction shape, finite fill or observed preservation failed')
        score = columnwise_nrmse(truth,prediction,mask)
        if (score['scorable'] != row['scorable']
                or not np.isclose(score['nrmse'],row['nrmse'],rtol=0,atol=1e-12)):
            raise ValueError('Saved NRMSE does not reproduce')
        verified.append(dict(repeat=row['repeat'],**score))
    return dict(track='saved_numeric_pilot_reevaluation',backend=run['backend'],pair=pair,
                source_git_commit=run['git_commit'],job_id=run['job_id'],hardware=run.get('hardware'),
                input_sha256=hashes,verified_prediction_batches=len(verified),scores=verified,
                observed_preserved_all=True,all_supported_filled=True,
                full_success_criterion_verified=False,note='One numeric pilot pair; full coverage remains required.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--pair',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.data_root,args.run_root,args.pair)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(backend=result['backend'],verified_prediction_batches=result['verified_prediction_batches'],nrmse=result['scores'][-1]['nrmse'])))


if __name__ == '__main__':
    main()
