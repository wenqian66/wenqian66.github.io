"""Project only Stage 1 evidence; never run the agent or contact a service.

python3 scripts/project-request-evidence.py --backend /path/to/ai_infra_agent
Add --check to verify the checked-in projection without writing it.
Requires pydantic (the backend's Python environment can be used).
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

WEBSITE = Path(__file__).resolve().parents[1]
OUTPUT = WEBSITE / 'src/data/offlineWalkthrough/requestEvidence.json'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project(backend):
    audit = backend / 'docs/audits/offline-deployment-walkthrough'
    manifests = {digest(p): p for p in audit.rglob('manifest.json')}
    spec = importlib.util.spec_from_file_location('request_schema', backend / 'tools/deployment_request.py')
    schema = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schema)
    tree = ast.parse((backend / 'agent/verifier.py').read_text())
    rules = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in {'KNOWN_ENGINES', 'WORKLOAD_HINTS'}}
    configs = [p for directory in ['fit_service/bundles', 'fit_service/.runtime/models']
               for p in (backend / directory).rglob('config.json')]
    records = {}
    for exported in ['runs.json', 'simulation/runs.json', 'simulation/catalog/runs.json']:
        for run in read(WEBSITE / 'src/data/offlineWalkthrough' / exported)['runs']:
            manifest_path = manifests[run['manifestHash']]
            root, meta = manifest_path.parent, read(manifest_path)
            require(meta['run_id'] == run['runId'], 'Exported run identity differs: ' + run['runId'])
            events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
            events = [e for e in events if e['attempt'] == events[-1]['attempt']]
            def artifact(stage):
                event, = [e for e in events if e['stage'] == stage]
                return event['outputs'][-1]
            parsed_path, identity_path, verified_path = map(artifact, ['parsed', 'model-identity', 'verified'])
            names = ['request.json', parsed_path, identity_path, verified_path,
                     'model-and-engine-inputs.json', 'events.jsonl', 'source-hashes.json']
            for name in names:
                require(digest(root / name) == meta['hashes'][name], 'Artifact changed: ' + name)
            sources = read(root / 'source-hashes.json')
            for name in ['agent/nl_extractor.py', 'agent/verifier.py', 'tools/deployment_request.py', 'tools/hf_config.py']:
                if digest(backend / name) != sources[name]:
                    # Historical attempts predate support for "FP16 for runtime".
                    historical = subprocess.check_output(['git', 'show', '35dbf0d:' + name], cwd=backend)
                    require(hashlib.sha256(historical).hexdigest() == sources[name], 'Recorded code differs: ' + name)
            request = read(root / 'request.json')
            draft = read(root / parsed_path)
            identity = read(root / identity_path)
            verified = read(root / verified_path)
            inputs = read(root / 'model-and-engine-inputs.json')
            def returned(stage, symbol, output):
                return any(e['stage'] == stage and e['symbol'] == symbol and e['outcome'] == 'returned'
                           and e['source'] == 'actual_code_execution' and output in e['outputs'] for e in events)
            require(returned('parsed', 'agent.nl_extractor.extract_draft', parsed_path), 'No extraction return')
            require(returned('verified', 'agent.verifier.verify', verified_path), 'No verifier return')
            # Validate using the exact schema whose hash the recording retained.
            schema.DeploymentRequestDraft.model_validate(draft)
            schema.DeploymentRequest.model_validate(verified)
            require(verified['draft'] == draft, 'Returned draft differs')
            require(request == run['request'], 'Exported request differs')
            provenance = {k: v for k, v in verified.items() if isinstance(v, dict) and 'value' in v}
            require(provenance == run['verified'], 'Exported Request fields differ')
            require(identity['repository_id'] == inputs['model'] and
                    identity['revision_resolved'] == inputs['revision'], 'Pinned identity differs')
            config_hash = inputs['bundle_files']['config.json']['sha256']
            matches = [p for p in configs if digest(p) == config_hash]
            require(bool(matches), 'Pinned config is missing: ' + inputs['model'])
            config = read(matches[0])
            # These recordings declare the limit directly; do not infer AutoConfig defaults.
            context = config.get('text_config', config).get('max_position_embeddings')
            require(isinstance(context, int) and context > 0, 'No explicit model context limit')
            argv = request.get('agent_argv')
            if argv is None and run.get('caseLabel'):
                fleet_path = artifact('fleet')
                require(digest(root / fleet_path) == meta['hashes'][fleet_path], 'Fleet artifact differs')
                names.append(fleet_path)
                contexts = {node['source']['kubernetes_context'] for node in read(root / fleet_path).values()}
                context_name, = contexts
                argv = ['apply', '--kube-context', context_name, '--release-name', request['release_name'],
                        '--image', request['image']]
                for feature in request['intended_features']:
                    argv.extend(['--intended-feature', feature])
                argv.append(request['raw_request'])
            records[run['manifestHash']] = {
                **({'agentArgv': argv} if argv else {}),
                'draft': draft, 'identity': identity, 'modelContextLimit': context,
                'originalRequest': verified['original_request'],
                'returnedNullFields': [k for k, v in verified.items() if v is None],
                'schemaAccepted': returned('parsed', 'agent.nl_extractor.extract_draft', parsed_path),
                'verifierReturned': returned('verified', 'agent.verifier.verify', verified_path),
                'sources': {'manifest': str(manifest_path.relative_to(backend)),
                            'configSha256': config_hash, 'revision': inputs['revision'],
                            'artifacts': {name: meta['hashes'][name] for name in names},
                            'code': {name: sources[name] for name in ['agent/nl_extractor.py', 'agent/verifier.py', 'tools/deployment_request.py', 'tools/hf_config.py']}},
            }
    return {'rules': {'engines': rules['KNOWN_ENGINES'], 'workloads': sorted(rules['WORKLOAD_HINTS'])}, 'runs': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = project(args.backend.resolve())
    encoded = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.check:
        require(OUTPUT.read_text() == encoded, 'Stage 1 projection is stale')
        print(f"Stage 1 projection matches all {len(result['runs'])} exported runs")
    else:
        OUTPUT.write_text(encoded)
        print(f"Projected Stage 1 evidence for {len(result['runs'])} runs")
