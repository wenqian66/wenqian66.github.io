import type { BackendResolutionEntry } from "../../lib/fitApi";
import { displayValue } from "../../lib/format";

/*
 * The estimator's own backend selections (fit/v1
 * explanation.backend_resolution.*), one row per returned entry, unchanged.
 * Separate from explanation.backends, which holds the KV dtype support check
 * and the configured MoE value.
 */
export default function BackendResolutionList({
  title,
  entries,
}: {
  title: string;
  entries: BackendResolutionEntry[] | null | undefined;
}) {
  if (entries === null || entries === undefined || entries.length === 0) return null;
  return (
    <div className="mt-3 text-xs">
      <p className="text-sm font-medium">
        {title} <span className="font-normal text-muted">({entries.length} {entries.length === 1 ? "entry" : "entries"})</span>
      </p>
      <div className="relative overflow-x-auto">
        <table className="w-full text-left">
          <thead className="text-muted">
            <tr>
              <th className="py-1 pr-3 font-normal">Status</th>
              <th className="py-1 pr-3 font-normal">Backend</th>
              <th className="py-1 pr-3 font-normal">Group or layer</th>
              <th className="py-1 pr-3 font-normal">Module</th>
              <th className="py-1 pr-3 font-normal">Phase</th>
              <th className="py-1 font-normal">Condition and detail</th>
            </tr>
          </thead>
          <tbody>
            {entries.map((entry, index) => {
              const { identity } = entry;
              // Resolved entries keep their trace in the raw record; any other
              // status shows what was tried and what stays uncovered.
              const showTrace = entry.status !== "resolved";
              return (
                <tr key={index} className="border-t border-line align-top">
                  <td className="py-1 pr-3">
                    <span
                      className={`rounded px-1 py-px text-[10px] font-medium uppercase tracking-wide ${
                        entry.status === "resolved" ? "bg-canvas text-muted" : "bg-warn/10 text-warn"
                      }`}
                    >
                      {entry.status}
                    </span>
                  </td>
                  <td className="py-1 pr-3 font-mono">{entry.backend_class !== null && entry.backend_class}</td>
                  <td className="py-1 pr-3 font-mono break-all">
                    {identity.group_or_layer !== null && identity.group_or_layer !== undefined && identity.group_or_layer}
                  </td>
                  <td className="py-1 pr-3 font-mono">{identity.module !== null && identity.module !== undefined && identity.module}</td>
                  <td className="py-1 pr-3">
                    {identity.phase !== null && identity.phase !== undefined && identity.phase}
                    {identity.execution_stage !== null && identity.execution_stage !== undefined && (
                      <span className="block text-muted">{identity.execution_stage}</span>
                    )}
                  </td>
                  <td className="py-1">
                    {entry.condition !== null && entry.condition !== undefined && <span className="block">{entry.condition}</span>}
                    {entry.fallback_backend !== null && entry.fallback_backend !== undefined && (
                      <span className="block text-muted">
                        Fallback: <span className="font-mono">{entry.fallback_backend}</span>
                      </span>
                    )}
                    {showTrace && entry.candidates_tried !== null && entry.candidates_tried !== undefined && (
                      <span className="block text-muted">
                        Candidates tried ({entry.candidates_tried.length}): {displayValue(entry.candidates_tried)}
                      </span>
                    )}
                    {showTrace && entry.uncovered_items !== null && entry.uncovered_items !== undefined && (
                      <span className="block text-muted">
                        Not covered ({entry.uncovered_items.length}): {displayValue(entry.uncovered_items)}
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
