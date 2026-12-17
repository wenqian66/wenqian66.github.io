import { useState, type ReactNode } from "react";
import type { EstimateResponse, KvCacheGroup, KvFormulaInputs } from "../../lib/fitApi";
import { displayValue, formatBytes, formatInt, humanize } from "../../lib/format";
import { COMPONENT_COLORS } from "../../lib/presentation";
import { CardRow, type CardSpec } from "./CalcCards";

const GROUP_NAMES: Record<string, string> = {
  full_attention: "Full attention",
  sliding_attention: "Sliding-window attention",
  mla: "MLA (compressed latent)",
  linear_attention: "Gated DeltaNet state",
  mamba: "Mamba state",
};

const BASIS_TEXT: Record<string, string> = {
  ceil_active_tokens_over_block_size: "context ÷ block size, rounded up",
  sliding_window_retention: "sliding-window retention bound",
  recurrent_align_chunk_peak: "one state page per prefill chunk (align-mode peak)",
};

interface Picture {
  group: KvCacheGroup;
  seqs: number;
  perRequest: number;
  usable: number;
  nulls: number;
  physical: number;
  poolBlockBytes: number;
  groupSize: number;
  pageBytes: number;
  result: number;
}

const int = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value);

/**
 * The simple block-pool picture is shown only for one full-context group in
 * the uniform-page shared pool, and only when the returned intermediate values
 * are consistent with each other. Otherwise the reason is returned and the
 * view falls back to a table of the returned values. Nothing is recomputed.
 */
function pictureFor(data: EstimateResponse): { picture: Picture } | { reason: string } {
  const kv = data.explanation.kv_cache;
  const f: KvFormulaInputs = kv.formula_inputs;
  const groups = kv.cache_groups;
  if (f.kv_formula_used !== "per_layer_grouped_shared_pool" || f.grouping_path !== "uniform_page_hybrid") {
    return { reason: "This layout is not the uniform shared block pool that the picture describes." };
  }
  if (groups.length !== 1 || f.cache_group_count !== 1) {
    return {
      reason: `This model has ${groups.length} cache groups that share one pool; the picture covers a single group only.`,
    };
  }
  const group = groups[0];
  if (group.blocks_basis !== "ceil_active_tokens_over_block_size" || group.sliding_window !== null) {
    return { reason: "Blocks for this group follow the sliding-window retention bound, not the full context." };
  }
  if ((f.recurrent_state_bytes_per_seq ?? 0) !== 0) {
    return { reason: "This model also keeps recurrent state per request, which the picture does not show." };
  }
  if ((group.padding_layer_count ?? 0) !== 0) {
    return { reason: "The group is padded with extra layer slots, which the picture does not show." };
  }
  const seqs = data.request.max_num_seqs;
  const values = [
    f.per_request_blocks, f.usable_pool_blocks_required, f.null_blocks, f.physical_pool_blocks_required,
    f.bytes_per_pool_block, f.max_group_size, group.page_size_bytes, group.blocks_per_request,
  ];
  if (!values.every(int)) return { reason: "Some intermediate values were not returned." };
  const consistent =
    f.per_request_blocks === group.blocks_per_request &&
    f.usable_pool_blocks_required === f.per_request_blocks! * seqs &&
    f.physical_pool_blocks_required === f.usable_pool_blocks_required! + f.null_blocks! &&
    f.bytes_per_pool_block === f.max_group_size! * group.page_size_bytes! &&
    f.physical_pool_blocks_required! * f.bytes_per_pool_block! === kv.value_bytes;
  if (!consistent || kv.value_bytes == null) return { reason: "The returned values do not line up with the simple picture." };
  return {
    picture: {
      group,
      seqs,
      perRequest: f.per_request_blocks!,
      usable: f.usable_pool_blocks_required!,
      nulls: f.null_blocks!,
      physical: f.physical_pool_blocks_required!,
      poolBlockBytes: f.bytes_per_pool_block!,
      groupSize: f.max_group_size!,
      pageBytes: group.page_size_bytes!,
      result: kv.value_bytes,
    },
  };
}

const MAX_SHAPES = 16;

/** One request's blocks, drawn as grouped shapes; the last shape may be partial. */
function RequestRow({ label, blocks, unit }: { label: string; blocks: number; unit: number }) {
  const full = Math.floor(blocks / unit);
  const rest = blocks % unit;
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 sm:flex-nowrap">
      <span className="w-20 shrink-0 text-xs text-muted">{label}</span>
      <span className="order-last flex w-full gap-[3px] sm:order-none sm:w-auto" aria-hidden="true">
        {Array.from({ length: full }, (_, index) => (
          <span
            key={index}
            className="h-2.5 w-2.5 shrink-0 rounded-[2px] sm:h-3 sm:w-3"
            style={{ background: COMPONENT_COLORS.kv_cache }}
          />
        ))}
        {rest > 0 && (
          <span className="h-2.5 w-2.5 shrink-0 sm:h-3 sm:w-3">
            <span
              className="block h-full rounded-[2px]"
              style={{ width: `${(rest / unit) * 100}%`, background: COMPONENT_COLORS.kv_cache }}
            />
          </span>
        )}
      </span>
      <span className="ml-auto shrink-0 text-xs tabular-nums">{formatInt(blocks)} blocks</span>
    </div>
  );
}

function PoolPicture({ p, maxModelLen }: { p: Picture; maxModelLen: number }) {
  const [card, setCard] = useState<string | null>(null);
  const unit = Math.max(1, Math.ceil(p.perRequest / MAX_SHAPES));
  const rows =
    p.seqs <= 6
      ? Array.from({ length: p.seqs }, (_, index) => index + 1)
      : [1, 2, 3, null, p.seqs];
  const g = p.group;
  const showDivision =
    int(g.active_seq_cap) && int(g.block_size) && Math.ceil(g.active_seq_cap / g.block_size) === p.perRequest;

  const cards: CardSpec[] = [
    { id: "request", title: "Per request", value: `${formatInt(p.perRequest)} blocks`, sub: `${formatInt(g.active_seq_cap ?? 0)}-token capacity` },
    { id: "pool", title: "Pool blocks", value: formatInt(p.physical), sub: `${p.seqs} × ${formatInt(p.perRequest)} + ${p.nulls} reserved` },
    { id: "block", title: "Bytes per pool block", value: formatBytes(p.poolBlockBytes), sub: `${formatInt(p.groupSize)} layer pages` },
    { id: "result", title: "KV cache", value: formatBytes(p.result), sub: "estimator result", result: true },
  ];

  let detail: ReactNode = null;
  if (card === "request") {
    detail = showDivision ? (
      <p>
        Each request may grow to <strong>{formatInt(g.active_seq_cap!)}</strong> tokens. At{" "}
        <strong>{formatInt(g.block_size!)}</strong> tokens per block that needs ⌈{formatInt(g.active_seq_cap!)} ÷{" "}
        {formatInt(g.block_size!)}⌉ = <strong>{formatInt(p.perRequest)}</strong> block positions.
        {g.active_seq_cap === maxModelLen && <span className="text-muted"> The capacity is your max context length.</span>}
      </p>
    ) : (
      <p>
        The estimator reserves <strong>{formatInt(p.perRequest)}</strong> block positions per request (
        {BASIS_TEXT[g.blocks_basis ?? ""] ?? "basis not reported"}).
      </p>
    );
  } else if (card === "pool") {
    detail = (
      <p>
        {p.seqs} declared {p.seqs === 1 ? "request" : "requests"} × {formatInt(p.perRequest)} blocks ={" "}
        {formatInt(p.usable)} usable blocks. The engine's block pool also keeps {p.nulls} reserved null{" "}
        {p.nulls === 1 ? "block" : "blocks"} that no request can use, so the pool needs{" "}
        <strong>{formatInt(p.physical)}</strong> physical blocks.
      </p>
    );
  } else if (card === "block") {
    detail = (
      <div className="space-y-1">
        <p>
          A pool block holds one page for every layer in the group: {formatInt(p.groupSize)} layers ×{" "}
          {formatBytes(p.pageBytes)} per page = <strong>{formatBytes(p.poolBlockBytes)}</strong> (
          {formatInt(p.poolBlockBytes)} bytes).
        </p>
        {int(g.per_token_bytes) && int(g.block_size) && g.per_token_bytes * g.block_size === p.pageBytes && (
          <p className="text-muted">
            One page is one layer's cache for {formatInt(g.block_size)} tokens: {formatInt(g.per_token_bytes)} bytes
            per token × {formatInt(g.block_size)} tokens = {formatInt(p.pageBytes)} bytes.
          </p>
        )}
      </div>
    );
  } else if (card === "result") {
    detail = (
      <p>
        {formatInt(p.physical)} pool blocks × {formatInt(p.poolBlockBytes)} bytes ={" "}
        <strong>{formatInt(p.result)} bytes</strong> ({formatBytes(p.result)}), the estimator's KV cache result.
      </p>
    );
  }

  return (
    <div className="space-y-4">
      <figure className="rounded border border-line p-3">
        <div className="space-y-1.5">
          {rows.map((row, index) =>
            row === null ? (
              <p key={`gap-${index}`} className="pl-[5.5rem] text-xs text-muted">
                ⋮ {p.seqs - 4} more requests of the same size
              </p>
            ) : (
              <RequestRow key={row} label={`Request ${row}`} blocks={p.perRequest} unit={unit} />
            ),
          )}
          <div className="flex items-center gap-2">
            <span className="w-20 shrink-0 text-xs text-muted">Reserved</span>
            <span
              aria-hidden="true"
              className="h-3 w-3 rounded-[2px] border border-ink/60"
              style={{ background: "repeating-linear-gradient(45deg, transparent 0 2px, var(--color-muted) 2px 3px)" }}
            />
            <span className="ml-auto text-xs tabular-nums">
              {p.nulls} null {p.nulls === 1 ? "block" : "blocks"}
            </span>
          </div>
        </div>
        <figcaption className="mt-3 border-t border-line pt-2 text-xs text-muted">
          Illustration of the estimator's sizing, not a runtime allocation trace. Each square stands for {unit}{" "}
          {unit === 1 ? "block" : "blocks"}
          {p.perRequest % unit ? "; a narrow last square is a partial group" : ""}. The hatched square is the
          reserved block itself. A block is a {formatInt(g.block_size ?? 0)}-token slot in the shared pool.
        </figcaption>
      </figure>
      <CardRow label="KV cache calculation steps" cards={cards} selected={card} onSelect={setCard} />
      {detail ? (
        <div className="rounded border border-line bg-panel p-3 text-sm">{detail}</div>
      ) : (
        <p className="text-xs text-muted">Select a step to see the arithmetic with this model's values.</p>
      )}
    </div>
  );
}

/** Compact table of the returned intermediate values, for every layout. */
export function KvTable({ data }: { data: EstimateResponse }) {
  const kv = data.explanation.kv_cache;
  const f = kv.formula_inputs;
  const rows: [string, unknown][] = [
    ["Blocks per request (all groups)", f.per_request_blocks],
    ["Declared requests", data.request.max_num_seqs],
    ["Usable pool blocks", f.usable_pool_blocks_required],
    ["Reserved null blocks", f.null_blocks],
    ["Physical pool blocks", f.physical_pool_blocks_required],
    ["Bytes per pool block", f.bytes_per_pool_block],
    ["Layer slots per pool block", f.max_group_size],
    ["Recurrent state per request (bytes)", f.recurrent_state_bytes_per_seq],
    ["KV cache result (bytes)", kv.value_bytes],
  ];
  return (
    <div className="space-y-3">
      <div className="relative overflow-x-auto">
        <table className="w-full text-left text-[13px]">
          <thead className="text-xs text-muted">
            <tr>
              {["Cache group", "Layers", "Block (tokens)", "Page bytes", "Blocks / request", "Counted by"].map((h) => (
                <th key={h} className="py-1 pr-3 font-normal">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {kv.cache_groups.map((group, index) => (
              <tr key={index} className="border-t border-line align-top">
                <td className="py-1 pr-3">
                  {GROUP_NAMES[group.name ?? ""] ?? humanize(String(group.name))}
                  {group.sliding_window !== null && (
                    <span className="block text-xs text-muted">window {formatInt(group.sliding_window)} tokens</span>
                  )}
                </td>
                <td className="py-1 pr-3 tabular-nums">
                  {displayValue(group.layer_count)}
                  {(group.padding_layer_count ?? 0) > 0 && (
                    <span className="block text-xs text-muted">+{group.padding_layer_count} padding</span>
                  )}
                </td>
                <td className="py-1 pr-3 tabular-nums">{displayValue(group.block_size)}</td>
                <td className="py-1 pr-3 tabular-nums">{displayValue(group.page_size_bytes)}</td>
                <td className="py-1 pr-3 tabular-nums">{displayValue(group.blocks_per_request)}</td>
                <td className="py-1 text-xs text-muted">{BASIS_TEXT[group.blocks_basis ?? ""] ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-sm">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-muted">{label}</dt>
            <dd className="text-right font-mono text-[13px]">{displayValue(value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

interface Inspection {
  groups: KvCacheGroup[];
  slots: number;
  poolBlockBytes: number;
  bytesPerElement: number | null;
  sumMatches: boolean;
}

/**
 * Progressive inspection needs the uniform-page pool and per-group values
 * that agree with it: every group's page has the same size, every group fills
 * the selected number of layer slots (real plus padding), and one pool block
 * is that many pages. Recurrent state is not ordinary K/V and is excluded.
 */
function inspectionFor(data: EstimateResponse): { inspection: Inspection } | { reason: string } {
  const kv = data.explanation.kv_cache;
  const f = kv.formula_inputs;
  if (f.kv_formula_used !== "per_layer_grouped_shared_pool" || f.grouping_path !== "uniform_page_hybrid") {
    return { reason: "Block inspection covers the uniform shared pool only." };
  }
  if ((f.recurrent_state_bytes_per_seq ?? 0) !== 0) {
    return { reason: "This model keeps recurrent state, which is not stored in K/V pages." };
  }
  const slots = f.selected_group_size;
  const blockBytes = f.bytes_per_pool_block;
  if (!int(slots) || !int(blockBytes) || kv.cache_groups.length === 0) {
    return { reason: "The pool's slot count or block size was not returned." };
  }
  for (const group of kv.cache_groups) {
    const ok =
      int(group.page_size_bytes) &&
      int(group.block_size) &&
      int(group.per_token_bytes) &&
      int(group.layer_count) &&
      group.padded_layer_count === slots &&
      group.layer_count + (group.padding_layer_count ?? 0) === slots &&
      group.page_size_bytes * slots === blockBytes;
    if (!ok) return { reason: "The returned group values do not line up with one shared block size." };
  }
  const sum = kv.cache_groups.reduce((total, group) => total + (group.blocks_per_request ?? 0), 0);
  return {
    inspection: {
      groups: kv.cache_groups,
      slots,
      poolBlockBytes: blockBytes,
      bytesPerElement: int(f.bytes_per_element) ? f.bytes_per_element : null,
      sumMatches: sum === f.per_request_blocks,
    },
  };
}

function expand(ranges: [number, number][] | null | undefined): number[] | null {
  if (!ranges) return null;
  const out: number[] = [];
  for (const [a, b] of ranges) for (let i = a; i <= b; i += 1) out.push(i);
  return out;
}

const groupName = (group: KvCacheGroup) => GROUP_NAMES[group.name ?? ""] ?? humanize(String(group.name));

function TokenBreakdown({ group, bpe }: { group: KvCacheGroup; bpe: number | null }) {
  const shape = group.layer_shape;
  if (!shape || bpe === null) {
    return <p className="text-muted">The per-token layout of this group was not returned, so it is not broken down.</p>;
  }
  if (shape.cache_type === "standard_kv") {
    const half = shape.kv_heads * shape.head_dim * bpe;
    if (2 * half !== group.per_token_bytes) {
      return <p className="text-muted">The returned per-token size does not match the layer shape; no breakdown is shown.</p>;
    }
    return (
      <div className="grid grid-cols-2 gap-2">
        {(["Key", "Value"] as const).map((label) => (
          <div key={label} className="rounded border border-line p-2">
            <p className="font-medium">{label}</p>
            <p className="text-xs text-muted">
              {shape.kv_heads} heads × {shape.head_dim} values × {bpe} B
            </p>
            <p className="tabular-nums">{formatInt(half)} B</p>
          </div>
        ))}
      </div>
    );
  }
  const latent = shape.kv_lora_rank * bpe;
  const rope = shape.qk_rope_head_dim * bpe;
  if (latent + rope !== group.per_token_bytes) {
    return <p className="text-muted">The returned per-token size does not match the layer shape; no breakdown is shown.</p>;
  }
  return (
    <div className="grid grid-cols-2 gap-2">
      <div className="rounded border border-line p-2">
        <p className="font-medium">Compressed latent</p>
        <p className="text-xs text-muted">
          {shape.kv_lora_rank} values × {bpe} B
        </p>
        <p className="tabular-nums">{formatInt(latent)} B</p>
      </div>
      <div className="rounded border border-line p-2">
        <p className="font-medium">Rotary key part</p>
        <p className="text-xs text-muted">
          {shape.qk_rope_head_dim} values × {bpe} B
        </p>
        <p className="tabular-nums">{formatInt(rope)} B</p>
      </div>
    </div>
  );
}

type Level = { kind: "pool" } | { kind: "block"; group: number } | { kind: "page"; group: number; slot: number };

/** Pool → block → page, one level at a time, with back navigation. */
function BlockInspector({ inspection }: { inspection: Inspection }) {
  const [level, setLevel] = useState<Level>({ kind: "pool" });
  const { groups, slots } = inspection;
  const group = level.kind === "pool" ? null : groups[level.group];
  const layers = group ? expand(group.layer_ranges) : null;
  const crumbs: { label: string; to: Level | null }[] = [
    { label: "Pool", to: level.kind === "pool" ? null : { kind: "pool" } },
    ...(level.kind !== "pool"
      ? [{ label: `Block (${groupName(group!)})`, to: level.kind === "page" ? ({ kind: "block", group: level.group } as Level) : null }]
      : []),
    ...(level.kind === "page" ? [{ label: "Page", to: null }] : []),
  ];

  let body: ReactNode;
  if (level.kind === "pool") {
    body = (
      <div className="space-y-2">
        <p>
          Every pool block has the same size: {formatInt(slots)} layer slots × {formatBytes(groups[0].page_size_bytes)}{" "}
          per page = {formatBytes(inspection.poolBlockBytes)}. A block serves one cache group.
          {inspection.sumMatches && groups.length > 1 && " The estimator counts blocks for each group and adds them per request."}
        </p>
        <ul className="space-y-1.5">
          {groups.map((item, index) => (
            <li key={item.group_id ?? index}>
              <button
                type="button"
                onClick={() => setLevel({ kind: "block", group: index })}
                className="flex min-h-11 w-full items-center justify-between gap-3 rounded border border-line bg-panel px-3 py-2 text-left hover:border-accent"
              >
                <span>
                  <span className="block font-medium">{groupName(item)}</span>
                  <span className="block text-xs text-muted">
                    {formatInt(item.layer_count ?? 0)} layers
                    {(item.padding_layer_count ?? 0) > 0 ? ` + ${item.padding_layer_count} padding slots` : ""} ·{" "}
                    {BASIS_TEXT[item.blocks_basis ?? ""] ?? "basis not reported"}
                  </span>
                </span>
                <span className="shrink-0 text-xs tabular-nums">
                  {formatInt(item.blocks_per_request ?? 0)} blocks / request ›
                </span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    );
  } else if (level.kind === "block" && group) {
    body = (
      <div className="space-y-2">
        <p>
          A block of this group holds one page for each of its {formatInt(slots)} layer slots:{" "}
          {formatInt(group.layer_count ?? 0)} real layers
          {(group.padding_layer_count ?? 0) > 0
            ? ` and ${group.padding_layer_count} padding slots that no layer uses but every block still reserves`
            : ""}
          . Select a slot to inspect its page.
        </p>
        <p className="text-xs text-muted">
          Slot order here is illustrative: the estimator records which layers belong to the group, not their position
          inside a block.
        </p>
        <div role="group" aria-label="Layer slots in one block" className="grid grid-cols-4 gap-1.5 sm:grid-cols-7">
          {Array.from({ length: slots }, (_, slot) => {
            const real = slot < (group.layer_count ?? 0);
            const layer = real && layers ? layers[slot] : null;
            return (
              <button
                key={slot}
                type="button"
                onClick={() => setLevel({ kind: "page", group: level.group, slot })}
                className="min-h-11 rounded border border-line px-1 py-1 text-center text-xs hover:border-accent"
                style={
                  real
                    ? { background: "color-mix(in srgb, var(--color-seg-kv) 25%, transparent)" }
                    : { background: "repeating-linear-gradient(45deg, transparent 0 3px, var(--color-line) 3px 5px)" }
                }
              >
                {real ? (layer !== null ? `Layer ${layer}` : `Slot ${slot + 1}`) : "Padding"}
              </button>
            );
          })}
        </div>
        {!layers && <p className="text-xs text-muted">Layer indices were not returned; slots are numbered instead.</p>}
      </div>
    );
  } else if (level.kind === "page" && group) {
    const real = level.slot < (group.layer_count ?? 0);
    const pageMatches = group.per_token_bytes! * group.block_size! === group.page_size_bytes;
    body = real ? (
      <div className="space-y-2">
        <p>
          One page holds this layer's cache for <strong>{formatInt(group.block_size!)}</strong> tokens
          {pageMatches && (
            <>
              : {formatInt(group.block_size!)} tokens × {formatInt(group.per_token_bytes!)} B per token ={" "}
              <strong>{formatBytes(group.page_size_bytes)}</strong>
            </>
          )}
          .
        </p>
        {!pageMatches && (
          <p className="text-xs text-muted">
            The page size ({formatInt(group.page_size_bytes!)} B) differs from tokens × bytes per token, so the split is
            not shown.
          </p>
        )}
        <p className="text-xs text-muted">Stored for each token in this layer:</p>
        <TokenBreakdown group={group} bpe={inspection.bytesPerElement} />
        <p className="text-xs text-muted">
          Queries are not stored. {group.sliding_window !== null ? `This group keeps tokens within its ${formatInt(group.sliding_window)}-token window; the estimator counts its blocks by the retention bound.` : ""}
        </p>
      </div>
    ) : (
      <p>
        A padding slot. The block reserves this {formatBytes(group.page_size_bytes)} page so that all blocks have the same
        size, but no layer of this group stores tokens in it.
      </p>
    );
  }

  return (
    <div className="rounded border border-line p-3">
      <nav aria-label="Inspection level" className="flex flex-wrap items-center gap-1 text-xs">
        {crumbs.map((crumb, index) => (
          <span key={crumb.label} className="flex items-center gap-1">
            {index > 0 && <span aria-hidden="true" className="text-muted">›</span>}
            {crumb.to ? (
              <button
                type="button"
                onClick={() => setLevel(crumb.to!)}
                className="min-h-8 text-accent underline underline-offset-2"
              >
                {crumb.label}
              </button>
            ) : (
              <span aria-current="step" className="font-medium">
                {crumb.label}
              </span>
            )}
          </span>
        ))}
      </nav>
      <div className="mt-2 text-sm" aria-live="polite">
        {body}
      </div>
    </div>
  );
}

export default function KvView({ data }: { data: EstimateResponse }) {
  const outcome = pictureFor(data);
  const inspect = inspectionFor(data);
  return (
    <div className="space-y-3 text-sm">
      <p className="text-muted">
        The KV cache is sized as a shared pool of fixed-size blocks, enough for every declared request to reach its
        full length at once.
      </p>
      {"picture" in outcome ? (
        <PoolPicture p={outcome.picture} maxModelLen={data.request.max_model_len} />
      ) : (
        <>
          <p className="text-xs text-muted">{outcome.reason} The values the estimator returned:</p>
          <KvTable data={data} />
        </>
      )}
      <div>
        <p className="font-medium">Inspect the pool</p>
        {"inspection" in inspect ? (
          <BlockInspector
            key={`${data.model.model_id}@${data.model.revision}:${JSON.stringify(data.request)}`}
            inspection={inspect.inspection}
          />
        ) : (
          <p className="text-xs text-muted">{inspect.reason}</p>
        )}
      </div>
    </div>
  );
}
