import { displayRequest, type RequestEvidence } from './requestEvidence';

const quote = (word: string) => /^[a-zA-Z0-9_@%+=:,./-]+$/.test(word)
  ? word : "'" + word.replaceAll("'", "'\"'\"'") + "'";

function invocationOptions(argv: string[]) {
  const options = [];
  // The recorded apply invocation ends with one positional deployment request.
  for (let index = 1; index + 1 < argv.length - 1; index += 2) {
    options.push({ flag: argv[index], text: quote(argv[index]) + ' ' + quote(argv[index + 1]) });
  }
  return options;
}

export function deploymentCommand({ agentArgv }: RequestEvidence) {
  if (!agentArgv?.length) return;
  return [
    'PYTHONPATH=. python -m agent ' + quote(agentArgv[0]),
    ...invocationOptions(agentArgv).map(option => option.text),
    quote(displayRequest(agentArgv[agentArgv.length - 1])),
  ].join(' \\\n  ');
}

export function FeatureArguments({ record }: { record: RequestEvidence }) {
  const options = invocationOptions(record.agentArgv ?? []).filter(option => option.flag === '--intended-feature');
  if (!options.length) return null;
  return <div className="request-feature-args" role="group" aria-label="Deployment arguments">
    {options.map((option, index) => <code key={index}>{option.text}{' \\'}</code>)}
  </div>;
}
