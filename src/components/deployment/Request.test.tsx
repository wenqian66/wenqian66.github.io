// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import DeploymentWalkthrough from '../DeploymentWalkthrough';
import { offlineRuns, simulatedRuns, type Run } from './OfflineWalkthrough';
import { Request } from './Request';
import { fromExportedRun, fromHistoricalRecord, outputValue, phraseMappings, requestChecks, secondaryChecks, type RequestEvidence } from './requestEvidence';
import { recordedScenario } from '../../data/recordedDeployment';

beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });
const allRuns = [...offlineRuns, ...simulatedRuns];
const tab = (name: string) => screen.getByRole('tab', { name });
function choose(run: Run) {
  fireEvent.change(screen.getByRole('combobox', { name: 'Model' }), { target: { value: run.request.model } });
  const picker = screen.queryByRole('combobox', { name: 'Run' });
  if (picker) fireEvent.change(picker, { target: { value: run.runId } });
}
function panel() { return screen.getByRole('tabpanel'); }

describe('Stage 1 through the normal page entry point', () => {
  it.each(allRuns.map(run => [run.runId, run] as const))('shows all three panels and this recording’s evidence: %s', (_, run) => {
    render(<DeploymentWalkthrough />); choose(run);
    expect(tab('Deterministic verifier').getAttribute('aria-selected')).toBe('true');
    const checks = within(panel().querySelector("table")!);
    expect(checks.getByRole('columnheader', { name: 'Check' })).toBeTruthy();
    expect(checks.getByRole('row', { name: /Context/ }).textContent).toContain(run.request.context.toLocaleString('en-US'));
    expect(checks.getByRole('row', { name: /Max sequences/ }).textContent).toContain(`${run.request.max_sequences} · positive integer`);
    expect(checks.queryByRole('row', { name: /^Target node/ })).toBeNull();
    expect(screen.getByText('Draft and provenance checks').closest('details')!.open).toBe(false);
    fireEvent.click(tab('LLM draft'));
    expect(document.querySelectorAll('blockquote')).toHaveLength(1);
    expect(document.querySelector('blockquote')!.textContent).toBe(run.request.raw_request);
    expect(screen.getByText('Saved draft JSON').closest('details')!.open).toBe(false);
    expect(JSON.parse(document.querySelector('pre')!.textContent!)).toEqual(fromExportedRun(run).draft);
    fireEvent.click(tab('Verified request'));
    expect(within(panel()).getByRole('heading', { name: 'Output to Plan' })).toBeTruthy();
    expect(within(panel()).getByText(run.request.model)).toBeTruthy();
    expect(within(panel()).getByText('Deferred to Plan')).toBeTruthy();
    const revision = within(panel()).getByText(run.model.revision.slice(0, 8) + '…');
    expect(revision.closest('details')!.open).toBe(false);
    fireEvent.click(revision);
    expect(within(panel()).getByText(run.model.revision)).toBeTruthy();
  });

  it('retains baseline 4096/4, expanded 8192/8, historical 4096/16 and GPT-OSS 1 without cross-run substitution', () => {
    render(<DeploymentWalkthrough />);
    expect(recordedScenario.request).toMatch(/4096/); expect(recordedScenario.request).toMatch(/16/);
    expect(screen.getByText('Request checks not recorded')).toBeTruthy();
    for (const [run, context, sequences] of [[offlineRuns[0], '4,096', '4'], [offlineRuns[1], '8,192', '8'],
      [simulatedRuns.find(r => r.id === 'gptoss120b-mxfp4')!, '4,096', '1']] as const) {
      choose(run); fireEvent.click(tab('Verified request'));
      const output = within(panel());
      expect(output.getByText(context + ' tokens')).toBeTruthy();
      expect(output.getByText(sequences, { selector: 'dd' })).toBeTruthy();
    }
  });

  it('keeps reasoning and auto-tool-choice outside the sentence and draft mappings', () => {
    render(<DeploymentWalkthrough />);
    for (const id of ['qwen3-reasoning', 'qwen25-auto-tool-choice']) {
      const run = simulatedRuns.find(r => r.id === id)!; choose(run);
      expect(screen.getByText('Additional run input').parentElement!.textContent).toContain(run.request.feature_request ?? 'reasoning');
      fireEvent.click(tab('LLM draft'));
      expect(document.querySelector('blockquote')!.textContent).toBe(run.request.raw_request);
      expect(document.querySelector('[data-source-field="workload_hint"]')).toBeNull();
      expect(document.querySelectorAll('[data-source-field]')).toHaveLength(4);
    }
  });

  it('supports keyboard cards and focus/click phrase-to-row selection', async () => {
    const user = userEvent.setup();
    render(<DeploymentWalkthrough />); choose(offlineRuns[0]);
    tab('Deterministic verifier').focus(); await user.keyboard('{ArrowLeft}');
    expect(tab('LLM draft').getAttribute('aria-expanded')).toBe('true');
    expect(document.activeElement).toBe(tab('LLM draft'));
    const row = screen.getByRole('button', { name: /max_model_len = 4,096/ });
    await user.click(row);
    expect(row.getAttribute('aria-pressed')).toBe('true');
    const phrase = document.querySelector('[data-source-field="max_model_len"]')!;
    expect(phrase.textContent).toBe('4096 tokens'); expect(phrase.getAttribute('data-active')).toBe('true');
    act(() => screen.getByRole('button', { name: /max_num_seqs = 4/ }).focus());
    expect(document.querySelector('[data-source-field="max_num_seqs"]')!.getAttribute('data-active')).toBe('true');
    tab('LLM draft').focus(); await user.keyboard('{End}');
    expect(tab('Verified request').getAttribute('aria-selected')).toBe('true');
    expect(screen.queryByText('Saved draft JSON')).toBeNull();
  });

  it('animates in sentence order, cancels on tab/stage changes, and resets by full Plan/Apply identity', () => {
    vi.useFakeTimers(); render(<DeploymentWalkthrough />); choose(offlineRuns[0]);
    fireEvent.click(tab('LLM draft'));
    const selected = () => document.querySelector('[data-source-field][data-active="true"]')?.getAttribute('data-source-field');
    expect(selected()).toBe('model_candidate');
    act(() => vi.advanceTimersByTime(1700)); expect(selected()).toBe('engine');
    act(() => vi.advanceTimersByTime(1700)); expect(selected()).toBe('max_model_len');
    choose(simulatedRuns[0]);
    expect(tab('Deterministic verifier').getAttribute('aria-selected')).toBe('true');
    act(() => vi.advanceTimersByTime(10000)); expect(selected()).toBeUndefined();
    fireEvent.click(tab('LLM draft')); expect(selected()).toBe('model_candidate');
    fireEvent.click(tab('Verified request')); expect(vi.getTimerCount()).toBe(0);
    fireEvent.click(tab('LLM draft'));
    fireEvent.click(screen.getByRole('button', { name: /2Plan/ }));
    expect(vi.getTimerCount()).toBe(0);
  });

  it('does not autoplay with reduced motion and still supports manual selection', () => {
    vi.useFakeTimers(); vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }));
    render(<DeploymentWalkthrough />); choose(offlineRuns[0]); fireEvent.click(tab('LLM draft'));
    act(() => vi.advanceTimersByTime(10000));
    expect(document.querySelector('[data-source-field][data-active="true"]')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /max_model_len = 4,096/ }));
    expect(document.querySelector('[data-source-field="max_model_len"]')!.getAttribute('data-active')).toBe('true');
    expect(vi.getTimerCount()).toBe(0);
  });

  it('historical Qwen has no draft, ticks, captured sequence count, or animation', () => {
    vi.useFakeTimers(); render(<DeploymentWalkthrough />);
    expect(screen.getByText('Request checks not recorded')).toBeTruthy();
    fireEvent.click(tab('LLM draft')); expect(screen.getByText('Draft not recorded')).toBeTruthy();
    expect(document.querySelector('blockquote')!.textContent).toBe(recordedScenario.request);
    expect(document.querySelector('[data-draft-field]')).toBeNull();
    fireEvent.click(tab('Verified request')); expect(screen.getByText('Verified request not recorded')).toBeTruthy();
    expect(screen.queryByText('✓ Pass')).toBeNull(); expect(vi.getTimerCount()).toBe(0);
  });
});

describe('evidence boundaries and display matching', () => {
  it('uses the supplied historical record and resets a directly reused component by full identity', () => {
    const { rerender, unmount } = render(<Request record={fromHistoricalRecord({ ...recordedScenario, request: 'Original custom sentence' })} reducedMotion={false} />);
    expect(screen.getByText('Original custom sentence')).toBeTruthy();
    rerender(<Request record={fromExportedRun(offlineRuns[0])} reducedMotion={false} />);
    fireEvent.click(tab('LLM draft'));
    rerender(<Request record={fromExportedRun(simulatedRuns[0])} reducedMotion={false} />);
    expect(tab('Deterministic verifier').getAttribute('aria-selected')).toBe('true');
    vi.useFakeTimers(); fireEvent.click(tab('LLM draft')); unmount(); expect(vi.getTimerCount()).toBe(0);
  });

  it('rejects bare numbers, absent phrases, repeated phrases and overlapping candidates', () => {
    expect(phraseMappings('Run M with 4096 and 4.', { max_model_len: 4096, max_num_seqs: 4 })).toEqual([]);
    expect(phraseMappings('4096 tokens then 4096 tokens; vLLM and vLLM', { max_model_len: 4096, engine: 'vllm' })).toEqual([]);
    expect(phraseMappings('M with 8 concurrent sequences.', { model_candidate: 'Absent', max_num_seqs: 4 })).toEqual([]);
    expect(phraseMappings('chat', { model_candidate: 'chat', workload_hint: 'chat' })).toEqual([]);
    const sentence = 'Use vLLM, 8,192 tokens, 8 concurrent sequences.';
    expect(phraseMappings(sentence, { max_model_len: 8192, max_num_seqs: 8, engine: 'vllm' }).map(m => sentence.slice(m.start, m.end)))
      .toEqual(['vLLM', '8,192 tokens', '8 concurrent sequences']);
  });

  it('validates actual evidence and only includes workload/target checks when their Request path supports them', () => {
    const record = fromExportedRun(offlineRuns[0]);
    expect(requestChecks(record).every(c => c.result === 'Pass')).toBe(true);
    expect(requestChecks(record).some(c => c.name === 'Workload')).toBe(true);
    const qwen3 = fromExportedRun(simulatedRuns.find(r => r.id === 'qwen3-reasoning')!);
    expect(requestChecks(qwen3).find(c => c.name === 'Context')!.evidence).toBe('0 < 4,096 ≤ 40,960 tokens');
    expect(requestChecks(qwen3).some(c => c.name === 'Workload')).toBe(false);
    const invalid = structuredClone(record);
    invalid.verified!.max_num_seqs!.value = 0;
    invalid.evidence!.modelContextLimit = 1;
    invalid.evidence!.identity.revision_resolved = 'wrong';
    expect(requestChecks(invalid).filter(c => c.result === 'Review').map(c => c.name)).toEqual(['Revision', 'Context', 'Max sequences']);
    const withTarget = structuredClone(record);
    withTarget.draft!.target_node = 'node-a'; withTarget.verified!.target_node = { value: 'node-a', user_said: true, verified_by: 'fleet_state', chosen_by: null };
    expect(requestChecks(withTarget).find(c => c.name === 'Target node')!.result).toBe('Pass');
    withTarget.verified!.target_node!.verified_by = 'startup_log';
    expect(requestChecks(withTarget).some(c => c.name === 'Target node')).toBe(false);
  });

  it('keeps defaulted, deferred, null and absent values distinct and names every provenance rule', () => {
    const record: RequestEvidence = structuredClone(fromExportedRun(offlineRuns[0]));
    record.draft!.max_model_len = null;
    record.verified!.max_model_len = { value: 4096, user_said: false, verified_by: null, chosen_by: 'planner_default' };
    record.draft!.max_num_seqs = null;
    record.verified!.max_num_seqs = { value: null, user_said: false, verified_by: null, chosen_by: 'deferred' };
    expect(requestChecks(record).find(c => c.name === 'Context')!.result).toBe('Defaulted');
    expect(requestChecks(record).find(c => c.name === 'Max sequences')!.result).toBe('Deferred');
    expect(outputValue('target_node', undefined)).toBe('Absent'); expect(outputValue('target_node', null)).toBe('null');
    expect(outputValue('target_node', record.verified!.target_node)).toBe('Deferred to Plan');
    expect(outputValue('runtime_dtype', record.verified!.runtime_dtype)).toBe('bfloat16 · from config');
    const checks = secondaryChecks(record);
    expect(checks.every(c => c.result === 'Pass')).toBe(true);
    expect(checks.length).toBe(Object.values(record.verified!).filter(Boolean).length + 3);
    record.verified!.engine!.verified_by = null;
    expect(secondaryChecks(record).find(c => c.name === 'engine')!.result).toBe('Review');
  });

  it('measures the phrase’s last wrapped rectangle and destination row again after resize', () => {
    let width = 800;
    const rect = (x: number, y: number, w: number, h: number) => ({ x, y, left: x, right: x + w, top: y, bottom: y + h, width: w, height: h, toJSON() {} });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('request-draft')) return rect(0, 0, width, 400);
      if (this.classList.contains('request-source')) return rect(0, 0, width / 2 - 20, 400);
      if (this.dataset.draftField) return rect(width / 2 + 20, 200, width / 2 - 40, 40);
      return rect(0, 0, 100, 20);
    });
    vi.spyOn(HTMLElement.prototype, 'getClientRects').mockReturnValue([rect(20, 70, 100, 20), rect(20, 90, 70, 20)] as unknown as DOMRectList);
    render(<Request record={fromExportedRun(offlineRuns[0])} reducedMotion />); fireEvent.click(tab('LLM draft'));
    fireEvent.click(screen.getByRole('button', { name: /max_model_len = 4,096/ }));
    const path = () => document.querySelector('svg.request-arrow > path')!.getAttribute('d');
    expect(path()).toBe('M 93 113 C 256.5 137, 256.5 220, 420 220');
    width = 1000; fireEvent(window, new Event('resize'));
    expect(path()).toBe('M 93 113 C 306.5 137, 306.5 220, 520 220');
  });
});
