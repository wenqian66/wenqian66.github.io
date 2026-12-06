import { displayValue, humanize } from "../../lib/format";

type Row = Record<string, unknown>;

function isPlainObject(value: unknown): value is Row {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * A returned value as structure: an object becomes nested label/value rows,
 * an array of objects becomes a table with one row per entry. Scalars and
 * arrays of scalars use displayValue. Nothing is computed or reordered.
 */
export function StructuredValue({ value, depth = 0 }: { value: unknown; depth?: number }) {
  if (Array.isArray(value) && value.length > 0 && value.every(isPlainObject)) {
    const columns = [...new Set(value.flatMap((item) => Object.keys(item)))];
    return (
      <div className="overflow-x-auto">
        <table className="mt-0.5 text-left text-[12px]">
          <thead className="text-muted">
            <tr>
              {columns.map((column) => (
                <th key={column} className="py-0.5 pr-3 font-normal">{humanize(column)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {value.map((item, index) => (
              <tr key={index} className="border-t border-line align-top">
                {columns.map((column) => (
                  <td key={column} className="py-0.5 pr-3">{displayValue(item[column])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  if (isPlainObject(value) && Object.keys(value).length > 0 && depth < 3) {
    return (
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 border-l border-line pl-2">
        {Object.entries(value).map(([key, item]) => (
          <div key={key} className="contents">
            <dt className="text-muted">{humanize(key)}</dt>
            <dd className="break-words"><StructuredValue value={item} depth={depth + 1} /></dd>
          </div>
        ))}
      </dl>
    );
  }
  return <>{displayValue(value)}</>;
}

export default function KeyValues({ rows }: { rows: [string, unknown][] }) {
  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-1.5 text-sm sm:grid-cols-[minmax(0,14rem)_1fr]">
      {rows.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-muted">{label}</dt>
          <dd className="font-mono text-[13px] break-words"><StructuredValue value={value} /></dd>
        </div>
      ))}
    </dl>
  );
}
