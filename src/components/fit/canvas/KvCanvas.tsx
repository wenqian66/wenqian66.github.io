import { useState } from "react";
import type { EstimateResponse, KvCacheGroup } from "../../../lib/fitApi";
import { formatBytes, formatInt, humanize } from "../../../lib/format";
import { COMPONENT_COLORS } from "../../../lib/presentation";
import { CanvasFrame, DetailPanel, FfnStrip, Stack, shown, type Detail } from "./Primitives";
import { RecurrentEvidence, RecurrentStateChain } from "../RecurrentState";

/*
 * KV cache: tools/fit_calculator._kv_cache_bytes_per_layer (vLLM adapter,
 * formula per_layer_grouped_shared_pool). Layers are bucketed by cache spec,
 * split into groups of the selected size, and each group reserves blocks per
 * request: ceil(active tokens / block) for full-context groups, or the
 * retention bound recorded in `swa_retention` for sliding-window groups.
 * The pool holds per-request blocks x requests + null blocks; each pool
 * block is one page per layer slot of the group using it. Every number shown
 * is a returned value; the browser only checks returned identities.
 */

const COLOR = COMPONENT_COLORS.kv_cache;
const TONES = [1, 0.55, 0.8, 0.4, 0.68];
const int = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value);
const fmt = (value: number) => formatInt(value);

const GROUP_LABEL: Record<string, string> = {
  full_attention: "Full attention",
  sliding_attention: "Sliding window",
  mla: "MLA latent",
  linear_attention: "Gated DeltaNet state",
  mamba: "Mamba state",
};
const RECURRENT_CACHE_TYPES = new Set(["recurrent_gated_deltanet", "recurrent_mamba"]);
const groupLabel = (group: KvCacheGroup) => GROUP_LABEL[group.name ?? ""] ?? humanize(String(group.name));
const expand = (ranges: [number, number][] | null | undefined) => {
  const out: number[] = [];
  for (const [a, b] of ranges ?? []) for (let i = a; i <= b; i += 1) out.push(i);
  return out;
};

type Selection =
  | { kind: "block"; block: number }
  | { kind: "pool" }
  | { kind: "page" }
  | { kind: "width"; part: string }
  | { kind: "summary" };

export default function KvCanvas({ data, previous }: { data: EstimateResponse; previous: EstimateResponse | null }) {
  const kv = data.explanation.kv_cache;
  const f = kv.formula_inputs;
  const groups = kv.cache_groups;
  const prev = previous?.explanation.kv_cache;
  const seqs = data.request.max_num_seqs;
  const layers = f.num_hidden_layers ?? data.model.structure?.num_hidden_layers ?? 0;
  const [groupIndex, setGroupIndex] = useState(0);
  const [request, setRequest] = useState(0);
  const [block, setBlock] = useState(0);
  const [slot, setSlot] = useState(0);
  const [view, setView] = useState<"request" | "pool" | "page">("request");
  const [sel, setSel] = useState<Selection>({ kind: "block", block: 0 });
  const group = groups[Math.min(groupIndex, groups.length - 1)];
  if (!group) return <p className="text-sm text-muted">No KV cache groups were returned for this estimate.</p>;
  // Recurrent state groups (present only when the service returns recurrent_state)
  // are explained by their own chain instead of the token-block panels.
  const recurrent = kv.recurrent_state ?? null;
  const showRecurrent = recurrent !== null && RECURRENT_CACHE_TYPES.has(group.cache_type ?? "");

  const owners: (number | null)[] = Array.from({ length: layers }, () => null);
  groups.forEach((item, index) => expand(item.layer_ranges).forEach((layer) => { if (layer < layers) owners[layer] = index; }));
  const groupLayers = expand(group.layer_ranges);
  const slots = int(f.selected_group_size) ? f.selected_group_size : int(group.padded_layer_count) ? group.padded_layer_count : groupLayers.length;
  const blocks = int(group.blocks_per_request) ? group.blocks_per_request : 0;
  const bs = group.block_size;
  const swa = group.swa_retention ?? null;
  const swaConsistent = swa !== null && swa.retention_cap_blocks === group.blocks_per_request;
  const groupOffset = groups.slice(0, groupIndex).reduce((sum, item) => sum + (item.blocks_per_request ?? 0), 0);
  const nulls = int(f.null_blocks) ? f.null_blocks : 0;
  const perRequest = int(f.per_request_blocks) ? f.per_request_blocks : null;
  const physical = f.physical_pool_blocks_required;
  const poolIndex = perRequest !== null ? nulls + request * perRequest + groupOffset + Math.min(block, blocks - 1) : null;

  // Returned identities, checked before an "=" is drawn.
  const hybrid = f.grouping_path === "recurrent_hybrid";
  const groupBlocks = groups.map(g => hybrid ? g.total_blocks_per_request : g.blocks_per_request);
  const sumOk = groupBlocks.every(int) && groupBlocks.reduce<number>((sum, v) => sum + v!, 0) === perRequest;
  const poolOk = perRequest !== null && int(f.null_blocks) && int(physical) && physical === perRequest * seqs + f.null_blocks;
  const blockOk = int(f.bytes_per_pool_block) && int(group.page_size_bytes) && group.page_size_bytes * slots === f.bytes_per_pool_block;
  const diagnostic = kv.value_bytes == null && int(kv.diagnostic_value_bytes);
  const result = diagnostic ? kv.diagnostic_value_bytes : kv.value_bytes;
  const poolFormula = f.kv_formula_used === "per_layer_recurrent_allocator_peak_shared_pool" ||
    (f.kv_formula_used === "per_layer_grouped_shared_pool" && f.recurrent_state_bytes_per_seq === 0);
  const totalOk = poolFormula && int(physical) && int(f.bytes_per_pool_block) && physical * f.bytes_per_pool_block === result;
  const payload = int(group.per_token_bytes) && int(bs) ? group.per_token_bytes * bs : null;
  const pageOk = payload != null && payload === group.page_size_bytes;
  const shape = group.layer_shape ?? null;
  const bpe = int(f.bytes_per_element) ? f.bytes_per_element : null;
  const slotLayer = slot < groupLayers.length ? groupLayers[slot] : null;

  const reset = (index: number) => {
    setGroupIndex(index);
    setBlock(0);
    setSlot(0);
    setSel({ kind: "block", block: 0 });
  };

  // ---------------- request stack ----------------
  const visibleBlocks = blocks <= 4 ? Array.from({ length: blocks }, (_, i) => i) : [0, 1, 2, null, blocks - 1];
  const tokenRange = (b: number) => (int(bs) ? `t${fmt(b * bs)}–t${fmt((b + 1) * bs - 1)}` : `block ${b}`);
  const requestPanel = (
    <Stack label="Request" index={request} count={seqs} onChange={(i) => setRequest(i)}
      title={<>Request {request + 1} <span className="font-normal text-muted">· {groupLabel(group)} group</span></>}
      note={`All ${seqs} declared requests are sized identically: the estimator reserves the same blocks for each.`}>
      <dl className="grid grid-cols-3 gap-2 text-center text-xs">
        <div><dt className="text-muted">{swa ? "Retained tokens" : "Token capacity"}</dt><dd className="font-mono">{shown(group.active_seq_cap, fmt)}</dd></div>
        <div><dt className="text-muted">Tokens per block</dt><dd className="font-mono">{shown(bs, fmt)}</dd></div>
        <div><dt className="text-muted">Block positions</dt><dd className="font-mono">{shown(group.blocks_per_request, fmt)}</dd></div>
      </dl>
      <div role="group" aria-label="Blocks of this request" className="mt-3 flex flex-wrap items-center gap-1.5">
        {visibleBlocks.map((b, i) =>
          b === null ? (
            <span key={`gap-${i}`} className="text-xs text-muted">… {fmt(blocks - 4)} more …</span>
          ) : (
            <button key={b} type="button" aria-pressed={block === b} onClick={() => { setBlock(b); setSel({ kind: "block", block: b }); }}
              className={`min-h-11 rounded border px-2 py-1 text-left font-mono text-[11px] ${block === b ? "border-accent bg-accent-soft" : "border-line hover:border-accent"}`}
              style={swa && b === blocks - 1 ? { backgroundImage: `repeating-linear-gradient(45deg, transparent 0 4px, color-mix(in srgb, ${COLOR} 30%, transparent) 4px 6px)` } : undefined}>
              <span className="block text-[10px] text-muted">Block {fmt(b)}</span>
              {swa && b === blocks - 1 ? "+1 bound" : tokenRange(b)}
            </button>
          ),
        )}
      </div>
    </Stack>
  );

  // ---------------- shared pool ----------------
  const SAMPLE = 60;
  const poolCells = int(physical) ? Math.min(physical, SAMPLE) : 0;
  const poolPanel = (
    <div className="min-w-0">
      <div className="flex items-baseline justify-between text-xs"><span className="text-muted">Shared pool</span><span className="font-mono">{shown(physical, fmt)} blocks</span></div>
      <div className="mt-2 rounded-lg border border-line bg-panel p-3">
        <div role="group" aria-label="Pool blocks (sample)" className="grid grid-cols-10 gap-1">
          {Array.from({ length: poolCells }, (_, i) => {
            const reserved = i < nulls;
            const selected = poolIndex === i;
            return (
              <button key={i} type="button" aria-label={reserved ? "Reserved null block" : `Pool block ${i}`}
                aria-pressed={selected} onClick={() => setSel({ kind: "pool" })}
                className={`aspect-square rounded-[3px] border ${selected ? "border-accent ring-2 ring-accent" : "border-line"}`}
                style={reserved ? { background: "repeating-linear-gradient(45deg, transparent 0 2px, var(--color-muted) 2px 3px)" } : selected ? { background: COLOR } : undefined} />
            );
          })}
        </div>
        <p className="mt-2 text-[11px] text-muted">
          Showing {fmt(poolCells)} of {shown(physical, fmt)} blocks; each cell is one block. Hatched: {fmt(nulls)} reserved null block{nulls === 1 ? "" : "s"}.
          {poolIndex !== null && poolIndex >= poolCells ? ` The selected block is beyond this sample (block ${fmt(poolIndex)}).` : ""}
          {" "}Which block id a request receives is not modeled; positions are illustrative.
        </p>
      </div>
    </div>
  );

  // ---------------- layer page stack ----------------
  const page = (
    <Stack label="Layer slot in the block" index={slot} count={slots} onChange={(i) => { setSlot(i); setSel({ kind: "page" }); }}
      title={slotLayer !== null ? <>Layer {slotLayer} <span className="font-normal text-muted">· {groupLabel(group)}</span></> : <>Padding slot</>}
      note={<>{fmt(slots)} pages make one pool block ({blockOk ? formatBytes(f.bytes_per_pool_block) : "size not consistent"}). Slot order is illustrative; the estimator records which layers belong to the group, not their slot position.</>}>
      {slotLayer === null ? (
        <p className="text-xs text-muted">Every block of this group reserves a page here, but no layer stores tokens in it ({fmt(group.padding_layer_count ?? 0)} padding slots).</p>
      ) : (
        <>
          <p className="text-xs text-muted">One page · {shown(bs, fmt)} tokens · {formatBytes(group.page_size_bytes)}</p>
          {payload != null && int(group.page_size_bytes) && group.page_size_bytes >= payload && <p className="mt-1 text-xs">
            {fmt(bs!)} tokens × {fmt(group.per_token_bytes!)} B payload{group.page_size_bytes !== payload && ` + ${fmt(group.page_size_bytes - payload)} B allocator padding`} = {fmt(group.page_size_bytes)} B per layer page
          </p>}
          {shape && shape.cache_type === "standard_kv" && bpe !== null && 2 * shape.kv_heads * shape.head_dim * bpe === group.per_token_bytes ? (
            <div className="mt-2 grid grid-cols-2 gap-2">
              {(["Keys", "Values"] as const).map((part, pi) => (
                <button key={part} type="button" aria-pressed={sel.kind === "width" && sel.part === part} onClick={() => setSel({ kind: "width", part })}
                  className={`rounded border p-2 text-left ${sel.kind === "width" && sel.part === part ? "border-accent bg-accent-soft" : "border-line"}`}>
                  <span className="text-xs font-medium">{part}</span>
                  <span className="mt-1 grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.min(shape.head_dim, 16)}, minmax(0,1fr))` }} aria-hidden="true">
                    {Array.from({ length: Math.min(shape.kv_heads, 8) * Math.min(shape.head_dim, 16) }, (_, i) => (
                      <span key={i} className="aspect-square rounded-[1px]" style={{ background: pi === 0 ? COLOR : "var(--color-seg-act)", opacity: 0.55 }} />
                    ))}
                  </span>
                  <span className="mt-1 block text-[10px] text-muted">
                    {shape.kv_heads} heads × {shape.head_dim} values{shape.kv_heads > 8 || shape.head_dim > 16 ? " (sample grid)" : ""} per token
                  </span>
                </button>
              ))}
            </div>
          ) : shape && shape.cache_type === "mla" && bpe !== null && (shape.kv_lora_rank + shape.qk_rope_head_dim) * bpe === group.per_token_bytes ? (
            <div className="mt-2 grid grid-cols-[3fr_1fr] gap-2">
              {([["Compressed latent", shape.kv_lora_rank], ["Rotary key", shape.qk_rope_head_dim]] as const).map(([part, n]) => (
                <button key={part} type="button" aria-pressed={sel.kind === "width" && sel.part === part} onClick={() => setSel({ kind: "width", part })}
                  className={`rounded border p-2 text-left text-xs ${sel.kind === "width" && sel.part === part ? "border-accent bg-accent-soft" : "border-line"}`}>
                  <span className="font-medium">{part}</span>
                  <span className="mt-1 block h-3 rounded-sm" style={{ background: COLOR, opacity: 0.6 }} aria-hidden="true" />
                  <span className="mt-1 block text-[10px] text-muted">{n} values per token</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="mt-2 text-xs text-muted">Per-token dimensions or element width are unavailable or inconsistent with the returned token payload.</p>
          )}
        </>
      )}
    </Stack>
  );

  // ---------------- detail ----------------
  let detail: Detail;
  if (sel.kind === "block") {
    detail = swa && sel.block === blocks - 1
      ? { title: "The extra block of the retention bound", meaning: "The sliding-window bound reserves one more block than the retained tokens fill.", values: [["Retained tokens", fmt(swa.retention_cap_tokens)], ["Blocks", fmt(swa.retention_cap_blocks)]], source: "fit_calculator._swa_peak_retention_blocks" }
      : { title: `Block ${fmt(sel.block)} of request ${request + 1}`, meaning: "A block holds a fixed number of a request's token positions for every layer of the group.", values: [["Token positions", tokenRange(sel.block)], ["Tokens per block", shown(bs, fmt)], ["Group", groupLabel(group)]], source: int(bs) ? `group.block_size = ${fmt(bs)} tokens` : "Block size unavailable" };
  } else if (sel.kind === "pool") {
    detail = { title: "Shared pool", meaning: "Every declared request's blocks for every group, plus the pool's reserved null block, all of one size.", values: [["Blocks per request (all groups)", shown(perRequest, fmt)], ["Requests", fmt(seqs)], ["Null blocks", shown(f.null_blocks, fmt)], ["Pool blocks", shown(physical, fmt)]], step: poolOk ? <>{fmt(perRequest!)} × {seqs} + {nulls} = {fmt(physical!)}</> : undefined, source: "physical_pool_blocks_required" };
  } else if (sel.kind === "page") {
    detail = { title: slotLayer !== null ? `Layer ${slotLayer} page` : "Padding slot page", meaning: "One layer's cache for one block of tokens.", values: [["Bytes per token", shown(group.per_token_bytes, fmt)], ["Tokens", shown(bs, fmt)], ["Page bytes", shown(group.page_size_bytes, fmt)]], step: pageOk ? <>{fmt(group.per_token_bytes!)} B × {bs} tokens = {fmt(group.page_size_bytes!)} B</> : undefined, source: "_resolve_post_unification_cache_layout" };
  } else if (sel.kind === "width") {
    const per = shape?.cache_type === "standard_kv" ? shape.kv_heads * shape.head_dim : sel.part === "Compressed latent" && shape?.cache_type === "mla" ? shape.kv_lora_rank : shape?.cache_type === "mla" ? shape.qk_rope_head_dim : null;
    detail = { title: `${sel.part}: storage width`, meaning: "Each stored value uses the KV cache storage width.", values: [["Values per token", shown(per, fmt)], ["Bytes per value", shown(bpe, fmt)], ["Bytes per token", per !== null && bpe !== null ? fmt(per * bpe) : "not returned"]], source: "kv_cache_storage_dtype · bytes_per_element" };
  } else {
    detail = { title: diagnostic ? "Shared-pool candidate" : "KV estimate", meaning: "Physical pool blocks times bytes per block.",
      values: [["Pool blocks", shown(physical, fmt)], ["Bytes per block", shown(f.bytes_per_pool_block, fmt)], ["Result", shown(result, fmt)]],
      step: totalOk ? <>{fmt(physical!)} × {fmt(f.bytes_per_pool_block!)} = {fmt(result!)} B</> : undefined, source: kv.method };
  }

  return (
    <CanvasFrame title="Explore a request's cache capacity" branch={`${f.kv_formula_used} · ${f.grouping_path}`}
      caption="A sizing calculation for every declared request at full length at once, not a live allocation trace or a throughput guarantee.">
      <div className="space-y-3">
        {hybrid && kv.value_bytes == null && <div className="rounded border border-warn/40 bg-warn-soft p-3 text-sm">
          <strong>{diagnostic ? `Shared-pool candidate · ${formatBytes(result)} (${fmt(result!)} B)` : "Shared-pool candidate unavailable"}</strong>
          <p>Excluded from the website total. {kv.not_modeled_detail ?? kv.not_modeled_reason ?? "The response gives no inclusion reason."}</p>
          {sumOk && int(f.bytes_per_pool_block) && <p className="mt-1 text-xs">
            Per request · {groups.map((g, i) => `${groupLabel(g)} ${fmt(groupBlocks[i]!)} blocks`).join(" + ")}.
            {" "}Each pool block spans {shown(f.selected_group_size, fmt)} layer slots.
          </p>}
          {kv.not_modeled_detail && kv.not_modeled_reason && <code>{kv.not_modeled_reason}</code>}
        </div>}
        {kv.recurrent_state_evidence && <RecurrentEvidence evidence={kv.recurrent_state_evidence} />}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-muted">Layer type:</span>
          {groups.map((item, index) => (
            <button key={item.group_id ?? index} type="button" aria-pressed={index === groupIndex} onClick={() => reset(index)}
              className={`min-h-9 rounded-full border px-3 text-xs ${index === groupIndex ? "border-accent bg-accent-soft" : "border-line"}`}>
              <span aria-hidden="true" className="mr-1 inline-block h-2 w-2 rounded-sm align-middle" style={{ background: COLOR, opacity: TONES[index % TONES.length] }} />
              {groupLabel(item)} · {item.layer_count} layers{(item.padding_layer_count ?? 0) > 0 ? ` + ${item.padding_layer_count} padding` : ""}
            </button>
          ))}
        </div>
        {layers > 0 && (
          <div>
            <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.min(layers, 48)}, minmax(0, 1fr))` }}>
              {owners.map((owner, index) => (
                <button key={index} type="button" aria-label={`Layer ${index}: ${owner === null ? "no cache group" : groupLabel(groups[owner])}`}
                  aria-pressed={owner === groupIndex} onClick={() => owner !== null && reset(owner)}
                  className={`h-4 rounded-[2px] ${owner === groupIndex ? "ring-1 ring-accent" : ""}`}
                  style={{ background: owner === null ? "var(--color-line)" : COLOR, opacity: owner === null ? 1 : TONES[owner % TONES.length] }} />
              ))}
            </div>
            {data.model.structure && <div className="mt-1"><FfnStrip variants={data.model.structure.variants} layers={layers} accent="var(--color-muted)" /></div>}
          </div>
        )}

        {showRecurrent ? (
          <RecurrentStateChain key={`${data.model.model_id}:${JSON.stringify(data.request)}`} state={recurrent!} maxModelLen={data.request.max_model_len} />
        ) : (
        <>
        <div role="tablist" aria-label="Inspection level" className="flex gap-1 lg:hidden">
          {(["request", "pool", "page"] as const).map((item) => (
            <button key={item} role="tab" aria-selected={view === item} type="button" onClick={() => setView(item)}
              className={`min-h-9 flex-1 rounded border text-xs ${view === item ? "border-accent bg-accent-soft" : "border-line"}`}>
              {item === "request" ? "Request" : item === "pool" ? "Pool" : "Layer page"}
            </button>
          ))}
        </div>
        <div className="grid gap-4 lg:grid-cols-[1.2fr_1fr_1.2fr]">
          <div className={view === "request" ? "" : "hidden lg:block"}>{requestPanel}</div>
          <div className={view === "pool" ? "" : "hidden lg:block"}>{poolPanel}</div>
          <div className={view === "page" ? "" : "hidden lg:block"}>{page}</div>
        </div>

        <div className="grid gap-3 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          <button type="button" aria-pressed={sel.kind === "summary"} onClick={() => setSel({ kind: "summary" })}
            className={`rounded border px-3 py-2 text-left text-sm ${sel.kind === "summary" ? "border-accent bg-accent-soft" : "border-line"}`}>
            <span className="block text-xs text-muted">Capacity summary</span>
            <span className="font-mono text-xs">
              {poolOk && totalOk ? <>
                {fmt(seqs)} requests × {fmt(perRequest!)} blocks{groups.length > 1 && sumOk && ` (${groupBlocks.map(v => fmt(v!)).join(" + ")})`} + {fmt(f.null_blocks!)} reserved = {fmt(physical!)} pool blocks
                <br />{fmt(physical!)} × {fmt(f.bytes_per_pool_block!)} B = <strong>{fmt(result!)} B</strong>{diagnostic && " · candidate"}
              </> : <>Capacity breakdown unavailable. The returned block counts, block size and result do not establish the pool equation.</>}
              {prev && prev.value_bytes !== kv.value_bytes ? <span className="text-accent"> · was {formatBytes(prev.value_bytes)}</span> : null}
            </span>
            {swa && (
              <span className="mt-1 block text-[11px] text-muted">
                Sliding window: retained tokens {fmt(swa.retention_cap_tokens)} (window {fmt(swa.sliding_window)}, {fmt(swa.max_in_flight_tokens)} tokens in flight, context {fmt(swa.max_model_len)}) → {fmt(swa.retention_cap_blocks)} blocks{swaConsistent ? "" : " (does not match the group's block count)"}.
              </span>
            )}
          </button>
          <DetailPanel detail={detail} accent={COLOR} />
        </div>
        </>
        )}
      </div>
    </CanvasFrame>
  );
}
