"""Export Stage 2 evidence from the seven catalog recordings, without running the agent."""
import argparse
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'src/data/offlineWalkthrough/simulation/catalog'
RECORDINGS = 'docs/audits/offline-deployment-walkthrough/followup/attempts/cli-schema-01'


def read(path, expected_hash):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f'Recording fingerprint mismatch: {path}')
    return json.loads(content)


def project(backend, run):
    root = backend / RECORDINGS / run['id']
    manifest = read(root / 'manifest.json', run['manifestHash'])
    if manifest['run_id'] != run['runId']:
        raise ValueError(f'Run identity mismatch: {root}')

    def artifact(name):
        path = f'artifacts/{name}.json'
        return read(root / path, manifest['hashes'][path])

    verified = artifact('006-verified')
    dtype = artifact('008-dtype')
    candidates = artifact('009-candidates')
    scheduler = artifact('010-scheduler')
    weights = artifact('011-weight-selection')
    placement = artifact('012-placement')
    estimate = artifact('014-estimate')
    feasibility = artifact('015-feasibility')
    selection = artifact('016-engine')
    plan = artifact('017-initial-plan')

    digest = plan['image_digest'].removeprefix('sha256:')
    schema = read(backend / 'schemas' / f"{plan['engine']}-{digest}.json",
                  run['model']['schema']['schema_file_sha256'])
    rules = schema['dtype_rules']
    supported = list(dict.fromkeys(dtype_name for rule in rules['supported_dtypes_by_min_cc']
                                   if float(run['resource']['compute_capability']) >= rule['min_cc']
                                   for dtype_name in rule['dtypes']))
    quant = plan['quant_method_raw']
    facts = run['model']['facts']
    blocked = facts['model_type'] in rules['float16_blocked_model_types']
    if verified['runtime_dtype']['user_said']:
        decision = 'request'
    elif quant:
        decision = 'quantization'
    elif blocked:
        decision = 'restriction'
    elif dtype['config_dtype'] in supported:
        decision = 'config'
    else:
        decision = 'fallback'

    # Card 5 uses the catalog's initial estimate. Check it against 014 to prevent
    # using a later reconciliation, even when the two estimates have equal totals.
    initial, = [e for e in run['estimates'] if e['reason'] == estimate['reason'] == 'initial candidate']
    if (any(estimate['estimate'][key] != value for key, value in initial['memory'].items())
            or any(estimate['accounting'][key]['status'] != value for key, value in initial['coverage'].items())
            or initial['partial'] != estimate['estimate']['is_partial'] or initial['fit'] != estimate['status']):
        raise ValueError(f"Initial estimate differs: {run['runId']}")
    candidate, = [c for c in feasibility['feasible'] + feasibility['excluded']
                  if c['engine'] == plan['engine'] and c['node'] == placement['node']]
    return {
        'dtype': {'decision': decision, 'runtime': dtype['runtime_dtype'], 'config': dtype['config_dtype'],
                  'quantization': quant, 'supported': supported,
                  'methodDtypes': schema['quantization_rules']['method_supported_dtypes'].get(quant, [])},
        'candidates': [{'engine': c['engine'], 'available': c['available'], 'compatible': c['compatible']}
                       for c in candidates['candidates']] +
                      [{'engine': name, 'available': False, 'compatible': False}
                       for name in candidates['chart_unavailable']],
        'weights': {'bytes': weights['weight_bytes'], 'files': len(weights['chosen_files']),
                    'format': weights['chosen_format'], 'source': weights['selection_source']},
        'scheduler': {'tokens': scheduler['effective_max_num_batched_tokens'], 'sequences': scheduler['effective_max_num_seqs'],
                      'requestedTokens': scheduler['requested_max_num_batched_tokens'],
                      'requestedSequences': scheduler['requested_max_num_seqs']},
        'placement': {'node': placement['node'], 'budgetGiB': candidate['free_vram_gb'], 'gpus': candidate['gpu_count'],
                      'feasible': candidate in feasibility['feasible']},
        'selection': {'reason': selection['selection_reason'], 'benchmark': selection['benchmark_used']},
        'plan': {k: plan[k] for k in ('engine', 'engine_version', 'image', 'artifact_repo', 'artifact_revision',
                                      'node', 'tensor_parallel', 'pipeline_parallel', 'runtime_dtype', 'kv_cache_dtype',
                                      'max_model_len', 'max_num_seqs', 'kv_budget_bytes_requested')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    runs = json.loads((DATA / 'runs.json').read_text())['runs']
    content = json.dumps({r['runId']: project(args.backend, r) for r in runs}, indent=2) + '\n'
    output = DATA / 'planEvidence.json'
    if args.check:
        if output.read_text() != content:
            raise SystemExit('Stage 2 evidence differs from the recordings')
    else:
        output.write_text(content)


if __name__ == '__main__':
    main()
