"""Project the missing Deploy and Verify evidence from the selected offline recordings."""
import argparse
import hashlib
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / 'src/data/offlineWalkthrough/simulation/catalog'


def read(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f'Fingerprint mismatch: {path}')
    return json.loads(content)


def project(attempts, run):
    simulation = run['simulation']
    root = attempts / simulation['attempt'] / run['id']
    manifest = read(root / 'manifest.json', run['manifestHash'])
    if manifest['run_id'] != run['runId'] or manifest['attempt_id'] != simulation['attempt']:
        raise ValueError(f'Recording mismatch: {root}')

    def artifact(path):
        return read(root / path, manifest['hashes'][path])

    def exchanges(kind):
        for path in sorted(manifest['hashes']):
            if path.endswith(f'-{kind}-request.json') and path.startswith('artifacts/'):
                seq = int(Path(path).name.split('-')[0])
                yield artifact(path), artifact(f'artifacts/{seq + 1:03}-{kind}-response.json')

    evidence = {}
    approval = simulation['approval']
    for request, response in exchanges('command'):
        cmd = request['command']
        if response['exit_code'] != 0:
            continue
        if cmd[:2] == ['helm', 'list'] and cmd[cmd.index('--filter') + 1] == f"^{approval['release_name']}$":
            evidence['releaseAvailable'] = json.loads(response['stdout']) == []
        if 'hf' in cmd and 'download' in cmd:
            cache = cmd[cmd.index('--cache-dir') + 1]
            if (cmd[cmd.index('--revision') + 1] != approval['pinned_revision']
                    or cmd.count('--include') != approval['fileCount']
                    or not response['stdout'].strip().removeprefix('path: ').startswith(cache + '/')):
                raise ValueError(f'Download evidence mismatch: {root}')
            evidence['downloadDirectory'] = cache

    for request, response in exchanges('endpoint'):
        if request['path'] == '/v1/models':
            ids = [item['id'] for item in response['body']['data']]
            if run['request']['model'] in ids:
                evidence['listedModel'] = run['request']['model']
        if request['path'] == '/v1/chat/completions':
            if response['body'] != simulation['success']['response']:
                raise ValueError(f'Chat evidence mismatch: {root}')
            evidence['prompt'] = next(m['content'] for m in reversed(request['body']['messages']) if m['role'] == 'user')
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempts', type=Path)
    runs = json.loads((CATALOG / 'runs.json').read_text())['runs']
    attempts = parser.parse_args().attempts
    evidence = {run['runId']: project(attempts, run) for run in runs}
    (CATALOG / 'deployEvidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
