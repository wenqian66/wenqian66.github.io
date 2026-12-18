import projection from '../../data/offlineWalkthrough/requestEvidence.json';
import type { RecordedScenario } from '../../data/recordedDeployment';
import type { Run } from './OfflineWalkthrough';

export interface Provenance {
  value: unknown; user_said: boolean; verified_by: string | null; chosen_by: string | null; reason?: string | null;
}
export interface RequestEvidence {
  id: string;
  sentence: string;
  editedForDisplay?: boolean;
  agentArgv?: string[];
  features?: string[];
  draft: Record<string, unknown> | null;
  verified: Record<string, Provenance | null | undefined> | null;
  evidence: {
    identity: { repository_id: string; revision_resolved: string };
    modelContextLimit: number;
    originalRequest: string;
    schemaAccepted: boolean;
    verifierReturned: boolean;
  } | null;
}
const records = projection.runs as Record<string, typeof projection.runs[keyof typeof projection.runs]>;

export function displayRequest(text: string): string {
  return text.replaceAll(' Use it for ordinary chat.', '');
}

export function fromExportedRun(run: Run): RequestEvidence {
  const saved = records[run.manifestHash];
  const sentence = displayRequest(run.request.raw_request);
  const editedForDisplay = sentence !== run.request.raw_request;
  const draft: RequestEvidence['draft'] = saved?.draft ? { ...saved.draft } : null;
  const verified: RequestEvidence['verified'] = saved
    ? { ...Object.fromEntries(saved.returnedNullFields.map(key => [key, null])), ...run.verified } : null;
  if (editedForDisplay) {
    if (draft && typeof draft.raw_request === 'string') draft.raw_request = displayRequest(draft.raw_request);
    // The recorder's stock chat sentence also produced a verifier row marked user_said.
    if (!/\bchat\b/i.test(sentence)) {
      if (draft?.workload_hint === 'chat' || draft?.workload_hint === 'ordinary chat') delete draft.workload_hint;
      if (verified?.workload_hint?.value === 'chat') delete verified.workload_hint;
    }
  }
  return {
    id: run.manifestHash, sentence, editedForDisplay,
    agentArgv: run.request.agent_argv ?? (saved && 'agentArgv' in saved ? saved.agentArgv : undefined),
    features: run.request.intended_features,
    draft, verified,
    evidence: saved ?? null,
  };
}
export function fromHistoricalRecord(record: RecordedScenario): RequestEvidence {
  return { id: record.id, sentence: record.request, draft: null, verified: null, evidence: null };
}

export const requestFields = [
  ['model', 'Model'], ['config_revision', 'Revision'], ['engine', 'Engine'],
  ['max_model_len', 'Context'], ['max_num_seqs', 'Max sequences'],
  ['runtime_dtype', 'Runtime dtype'], ['target_node', 'Target node'],
] as const;
export const draftFields = ['model_candidate', 'engine', 'max_model_len', 'max_num_seqs',
  'workload_hint', 'target_node', 'config_revision', 'runtime_dtype', 'kv_cache_dtype',
  'accelerator', 'cpu_cores', 'max_num_batched_tokens', 'n_parallel', 'concurrency',
  'quantization', 'multi_turn', 'mm_limits', 'speculative_requested'];
export const formatValue = (value: unknown): string => value === undefined ? 'Absent' : value === null ? 'null' :
  typeof value === 'number' ? value.toLocaleString('en-US') : typeof value === 'object' ? JSON.stringify(value) : String(value);
export const shortRevision = (value: string) => value.slice(0, 8) + '…';
export function outputValue(field: string, provenance: Provenance | null | undefined): string {
  if (provenance === undefined) return 'Absent';
  if (provenance === null) return 'null';
  const { value, chosen_by, verified_by } = provenance;
  if (value === null && (chosen_by === 'deferred' || chosen_by === 'planner_default')) return 'Deferred to Plan';
  if (value === null && verified_by === 'not_applicable') return 'null · not applicable';
  const formatted = field === 'engine' && value === 'vllm' ? 'vLLM' : formatValue(value);
  const units = field === 'max_model_len' && typeof value === 'number' ? ' tokens' : '';
  const source = chosen_by === 'hf_config.dtype' ? ' · from config' : chosen_by && field !== 'config_revision' ? ' · defaulted by ' + chosen_by : '';
  return formatted + units + (field === 'runtime_dtype' && provenance.user_said ? ' · user request · ' + verified_by : source);
}

export interface Mapping { field: string; start: number; end: number }
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
/** Display-only matching, not backend-recorded token alignments. Ambiguity has no arrow. */
export function phraseMappings(sentence: string, draft: Record<string, unknown>): Mapping[] {
  const mappings: Mapping[] = [];
  for (const field of draftFields) {
    const value = draft[field];
    if (value == null) continue;
    let pattern: string;
    if (field === 'max_model_len' && typeof value === 'number') {
      const number = '(?:' + escape(String(value)) + '|' + escape(value.toLocaleString('en-US')) + ')';
      pattern = `\\b${number}\\s+(?:tokens?\\b|(?:token\\s+)?context\\b)|\\bcontext(?:\\s+(?:length|window))?\\s*(?:of|:|=)?\\s*${number}\\b`;
    } else if (field === 'max_num_seqs' && typeof value === 'number') {
      const number = '(?:' + escape(String(value)) + '|' + escape(value.toLocaleString('en-US')) + ')';
      pattern = `\\b${number}\\s+(?:concurrent\\s+|parallel\\s+)?sequences?\\b|\\bmax(?:imum)?(?:\\s+concurrent)?\\s+sequences?\\s*(?:of|:|=)?\\s*${number}\\b`;
    } else if (field === 'runtime_dtype' && /^(fp16|float16|half)$/i.test(String(value))) {
      pattern = '\\b(?:FP16 for runtime|runtime dtype float16)\\b';
    } else if (['model_candidate', 'engine', 'workload_hint', 'target_node', 'config_revision'].includes(field) && typeof value === 'string' && value) {
      pattern = `(?<![\\w/.-])${escape(value)}(?![\\w/.-])`;
    } else continue;
    let matches = [...sentence.matchAll(new RegExp(pattern, 'gi'))];
    if (field === 'max_model_len' && typeof value === 'number') {
      const tokenMatches = [...sentence.matchAll(new RegExp(`\\b(?:${escape(String(value))}|${escape(value.toLocaleString('en-US'))})\\s+tokens?\\b`, 'gi'))];
      if (tokenMatches.length) matches = tokenMatches;
    }
    if (matches.length === 1) mappings.push({ field, start: matches[0].index!, end: matches[0].index! + matches[0][0].length });
  }
  // Reject overlapping candidates rather than assigning the same phrase to two fields.
  return mappings.filter(a => !mappings.some(b => a !== b && a.start < b.end && b.start < a.end)).sort((a, b) => a.start - b.start);
}

export interface Check { name: string; evidence: string; result: 'Pass' | 'Review' | 'Defaulted' | 'Deferred' }
export function requestChecks(record: RequestEvidence): Check[] {
  const { draft, verified: v, evidence: e } = record;
  if (!draft || !v || !e?.verifierReturned) return [];
  const rows: Check[] = [];
  const add = (name: string, evidence: string, valid: boolean) => rows.push({ name, evidence, result: valid ? 'Pass' : 'Review' });
  const userChecked = (field: string, checker: string) => v[field]?.user_said === true && v[field]?.verified_by === checker && draft[field] != null;
  add('Model', `${formatValue(v.model?.value)} = repo ID`, v.model?.verified_by === 'huggingface_hub' && v.model.value === e.identity.repository_id);
  const revision = v.config_revision?.value;
  add('Revision', `${typeof revision === 'string' ? shortRevision(revision) : formatValue(revision)} · 40 hex chars`,
    typeof revision === 'string' && /^[a-f0-9]{40}$/.test(revision) && revision === e.identity.revision_resolved &&
    (v.config_revision?.verified_by === 'huggingface_hub' || v.config_revision?.chosen_by === 'resolved_huggingface_revision'));
  if (userChecked('engine', 'engine_selector') && v.engine?.value !== null) {
    const engines: Record<string, string> = projection.rules.engines;
    add('Engine', `${outputValue('engine', v.engine)} · engine rules passed`, engines[String(draft.engine).trim().toLowerCase()] === v.engine?.value);
  } else if (v.engine) rows.push({ name: 'Engine', evidence: outputValue('engine', v.engine), result: v.engine.value === null ? 'Deferred' : 'Defaulted' });
  if (userChecked('max_model_len', 'hf_config')) {
    const n = v.max_model_len?.value;
    add('Context', `0 < ${formatValue(n)} ≤ ${formatValue(e.modelContextLimit)} tokens`,
      typeof n === 'number' && n === draft.max_model_len && n > 0 && n <= e.modelContextLimit);
  } else if (v.max_model_len) rows.push({ name: 'Context', evidence: outputValue('max_model_len', v.max_model_len), result: 'Defaulted' });
  if (userChecked('max_num_seqs', 'verifier')) {
    const n = v.max_num_seqs?.value;
    add('Max sequences', `${formatValue(n)} · positive integer`, typeof n === 'number' && Number.isInteger(n) && n > 0 && n === draft.max_num_seqs);
  } else if (v.max_num_seqs) rows.push({ name: 'Max sequences', evidence: outputValue('max_num_seqs', v.max_num_seqs), result: v.max_num_seqs.value === null ? 'Deferred' : 'Defaulted' });
  if (userChecked('runtime_dtype', 'verifier')) add('Runtime dtype',
    `${draft.runtime_dtype} → ${v.runtime_dtype?.value} · verifier`, Boolean(v.runtime_dtype?.value));
  if (userChecked('workload_hint', 'verifier')) add('Workload', `${formatValue(v.workload_hint?.value)} · supported workload`,
    projection.rules.workloads.includes(String(v.workload_hint?.value)) && String(draft.workload_hint).toLowerCase().replace(/^ordinary chat$/, 'chat') === v.workload_hint?.value);
  // fleet_state provenance is emitted only after Request-time reachability verification.
  if (userChecked('target_node', 'fleet_state')) add('Target node', `${formatValue(v.target_node?.value)} · reachable in Request fleet check`, draft.target_node === v.target_node?.value);
  return rows;
}
export function secondaryChecks(record: RequestEvidence): Check[] {
  const { draft, verified, evidence } = record;
  if (!draft || !verified || !evidence) return [];
  const row = (name: string, text: string, valid: boolean): Check => ({ name, evidence: text, result: valid ? 'Pass' : 'Review' });
  return [row('Draft schema', 'DeploymentRequestDraft · extract_draft', evidence.schemaAccepted),
    ...(record.editedForDisplay ? [] : [row('Request text', 'Preserved verbatim',
      draft.raw_request === record.sentence && evidence.originalRequest === record.sentence)]),
    row('Unsupported mentions', 'unsupported_mentions = []', Array.isArray(draft.unsupported_mentions) && draft.unsupported_mentions.length === 0),
    ...Object.entries(verified).flatMap(([field, p]) => p ? [row(field,
      [p.verified_by && `Checker: ${p.verified_by}`, p.chosen_by && `Selection rule: ${p.chosen_by}`].filter(Boolean).join(' · ') || 'No named checker or selection rule',
      evidence.verifierReturned && Boolean(p.verified_by || p.chosen_by))] : [])];
}
