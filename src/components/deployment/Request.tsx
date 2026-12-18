import { Fragment, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { draftFields, formatValue, outputValue, phraseMappings, requestChecks, requestFields,
  secondaryChecks, shortRevision, type Check, type RequestEvidence } from './requestEvidence';
import { FeatureArguments } from './DeploymentCommand';
import './Request.css';

const panels = ['LLM draft', 'Deterministic verifier', 'Verified request'] as const;

/** A full recording identity remounts both selection and animation state. */
export function Request({ record, reducedMotion }: { record: RequestEvidence; reducedMotion: boolean }) {
  return <RequestPanels key={record.id} record={record} reducedMotion={reducedMotion} />;
}
function RequestPanels({ record, reducedMotion }: { record: RequestEvidence; reducedMotion: boolean }) {
  const [selected, setSelected] = useState(1);
  const id = useId();
  return <div className="request-stage" data-request-run={record.id}>
    {selected !== 0 && <Sentence record={record} />}
    <div className="request-cards" role="tablist" aria-label="Request verification flow">
      {panels.map((label, index) => <Fragment key={label}>
        {index > 0 && <span className="request-connector" aria-hidden="true">→</span>}
        <button type="button" role="tab" id={`${id}-tab-${index}`} aria-selected={selected === index}
          aria-expanded={selected === index} aria-controls={`${id}-panel-${index}`} tabIndex={selected === index ? 0 : -1}
          onClick={() => setSelected(index)} onKeyDown={event => {
            const next = { ArrowRight: (index + 1) % 3, ArrowLeft: (index + 2) % 3, Home: 0, End: 2 }[event.key];
            if (next === undefined) return;
            event.preventDefault(); setSelected(next);
            document.getElementById(`${id}-tab-${next}`)?.focus();
          }}>{label}<span aria-hidden="true">{selected === index ? '⌃' : '⌄'}</span></button>
      </Fragment>)}
    </div>
    {panels.map((label, index) => <div key={label} role="tabpanel" hidden={selected !== index}
      id={`${id}-panel-${index}`} aria-labelledby={`${id}-tab-${index}`}>
      {selected === index && (index === 0 ? <Draft record={record} reducedMotion={reducedMotion} /> :
        index === 1 ? <Verifier record={record} /> : <Verified record={record} />)}
    </div>)}
  </div>;
}
function RunInput({ record }: { record: RequestEvidence }) {
  return Boolean(record.features?.length) && <p className="mt-3 text-sm"><strong>Run input</strong><br />
    <code>intended_features = {JSON.stringify(record.features)}</code></p>;
}
function Sentence({ record }: { record: RequestEvidence }) {
  const { sentence, draft } = record;
  const dtype = draft && phraseMappings(sentence, draft).find(mapping => mapping.field === 'runtime_dtype');
  return <section className="request-sentence"><h3>User request</h3>
    <FeatureArguments record={record} />
    <blockquote>{dtype ? <>{sentence.slice(0, dtype.start)}<strong>{sentence.slice(dtype.start, dtype.end)}</strong>{sentence.slice(dtype.end)}</> : sentence}</blockquote>
  </section>;
}
function Missing({ children }: { children: string }) { return <p className="request-missing" role="note">{children}</p>; }

function Draft({ record, reducedMotion }: { record: RequestEvidence; reducedMotion: boolean }) {
  const { sentence, draft } = record;
  const mappings = useMemo(() => draft ? phraseMappings(sentence, draft) : [], [sentence, draft]);
  const [active, setActive] = useState<string | null>(null);
  const [manual, setManual] = useState(false);
  const [path, setPath] = useState('');
  const container = useRef<HTMLDivElement>(null);
  const phrases = useRef(new Map<string, HTMLSpanElement>());
  const rows = useRef(new Map<string, HTMLButtonElement>());
  const arrowId = useId();
  useEffect(() => {
    if (reducedMotion || manual || !mappings.length) return;
    let index = 0;
    setActive(mappings[0].field);
    const timer = window.setInterval(() => {
      index += 1;
      if (index < mappings.length) setActive(mappings[index].field);
      else window.clearInterval(timer);
    }, 1700);
    return () => window.clearInterval(timer);
  }, [mappings, reducedMotion, manual]);
  useLayoutEffect(() => {
    if (!active) { setPath(''); return; }
    const host = container.current, phrase = phrases.current.get(active), row = rows.current.get(active);
    if (!host || !phrase || !row) { setPath(''); return; }
    let cancelled = false;
    const measure = () => {
      if (cancelled) return;
      const bounds = host.getBoundingClientRect();
      const pieces = phrase.getClientRects();
      const source = pieces[pieces.length - 1];
      const target = row.getBoundingClientRect();
      if (!source || !bounds.width || !target.width) { setPath(''); return; }
      const x1 = source.right - bounds.left + 3, y1 = source.bottom - bounds.top + 3;
      const stacked = target.top > host.querySelector('.request-source')!.getBoundingClientRect().bottom;
      const x2 = (stacked ? target.right : target.left) - bounds.left, y2 = (target.top + target.bottom) / 2 - bounds.top;
      const bend = stacked ? bounds.width - 3 : x1 + (x2 - x1) / 2;
      setPath(`M ${x1} ${y1} C ${bend} ${y1 + 24}, ${bend} ${y2}, ${x2} ${y2}`);
    };
    measure();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    observer?.observe(host); observer?.observe(row); observer?.observe(host.querySelector('.request-source')!);
    window.addEventListener('resize', measure);
    void document.fonts?.ready.then(measure);
    return () => { cancelled = true; observer?.disconnect(); window.removeEventListener('resize', measure); };
  }, [active, sentence]);
  const select = (field: string) => { setManual(true); setActive(field); };
  const parts = [];
  let cursor = 0;
  for (const mapping of mappings) {
    parts.push(sentence.slice(cursor, mapping.start));
    parts.push(<span key={mapping.field} ref={node => { if (node) phrases.current.set(mapping.field, node); else phrases.current.delete(mapping.field); }}
      data-source-field={mapping.field} data-active={active === mapping.field} className={"request-phrase" + (mapping.field === "runtime_dtype" ? " bg-accent-soft" : "")}>{sentence.slice(mapping.start, mapping.end)}</span>);
    cursor = mapping.end;
  }
  parts.push(sentence.slice(cursor));
  return <div>
    <div className="request-draft" ref={container}>
      <section className="request-source request-box"><h3>User request</h3><FeatureArguments record={record} /><blockquote>{parts}</blockquote></section>
      <section className="request-box request-draft-fields"><h3>Draft</h3>
        {!draft ? <Missing>Draft not recorded</Missing> : <div className="request-rows">{draftFields.filter(field =>
          ['model_candidate', 'engine', 'max_model_len', 'max_num_seqs'].includes(field) ||
          (draft[field] != null && draft[field] !== false)).map(field => {
          const mapped = mappings.some(m => m.field === field);
          const contents = <><code>{field}</code><span>{formatValue(draft[field])}</span></>;
          return mapped ? <button key={field} type="button" className="request-draft-row" data-draft-field={field} data-active={active === field}
            aria-pressed={active === field} aria-label={`${field} = ${formatValue(draft[field])}; highlight source phrase`}
            ref={node => { if (node) rows.current.set(field, node); else rows.current.delete(field); }}
            onClick={() => select(field)} onFocus={() => select(field)}>{contents}</button> :
            <div key={field} className="request-draft-row" data-draft-field={field}>{contents}</div>;
        })}</div>}
        <RunInput record={record} />
      </section>
      {path && <svg className="request-arrow" aria-hidden="true" data-arrow-field={active}>
        <defs><marker id={arrowId} markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="currentColor" /></marker></defs>
        <path d={path} fill="none" stroke="currentColor" strokeWidth="2" markerEnd={`url(#${arrowId})`} />
      </svg>}
    </div>
    {draft && <><p className="request-caption">Select a draft field to highlight its matching phrase.</p>
      <details className="request-disclosure"><summary>{record.editedForDisplay ? 'Draft JSON' : 'Saved draft JSON'}</summary>
        <pre>{JSON.stringify(draft, null, 2)}</pre></details></>}
  </div>;
}
function Ticket({ rows }: { rows: Check[] }) {
  return <table className="request-ticket"><thead><tr><th scope="col">Check</th><th scope="col">Evidence</th><th scope="col">Result</th></tr></thead>
    <tbody>{rows.map(row => <tr key={row.name}><th scope="row">{row.name}</th><td>{row.evidence}</td>
      <td className={row.result === 'Pass' ? 'request-pass' : 'request-neutral'}>{row.result === 'Pass' ? '✓ Pass' : row.result}</td></tr>)}</tbody></table>;
}
function Verifier({ record }: { record: RequestEvidence }) {
  if (!record.evidence?.verifierReturned) return <Missing>Request checks not recorded</Missing>;
  return <section className="request-box request-validation"><p className="request-input"><strong>Input</strong> Draft + pinned model config</p>
    <h3>Output · validation checks</h3><Ticket rows={requestChecks(record)} />
    <p className="request-caption">The sequence check validates a positive integer. GPU capacity is evaluated in Plan.</p>
    <details className="request-disclosure"><summary>Draft and provenance checks</summary><Ticket rows={secondaryChecks(record)} /></details>
  </section>;
}
function Verified({ record }: { record: RequestEvidence }) {
  if (!record.verified) return <Missing>Verified request not recorded</Missing>;
  return <section className="request-box request-output"><h3>Output to Plan</h3>
    <dl>{requestFields.map(([field, label]) => {
      const p = record.verified![field];
      return <div key={field} className={field === "runtime_dtype" && p?.user_said ? "bg-accent-soft" : undefined}><dt>{label}</dt><dd>{field === 'config_revision' && typeof p?.value === 'string' ?
        <details><summary>{shortRevision(p.value)}</summary><code>{p.value}</code></details> : outputValue(field, p)}</dd></div>;
    })}{record.features?.length ? <div><dt>Requested feature</dt><dd>{record.features.join(", ")} · deployment CLI</dd></div> : null}</dl>
  </section>;
}
