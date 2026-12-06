import type { EstimateResponse, Gap } from "../../lib/fitApi";
import { humanize } from "../../lib/format";
import { shortLabel } from "../../lib/presentation";

/** Coverage ids the estimator marks as not applicable (e.g. mla_..._not_applicable). */
const NOT_APPLICABLE = /_?not_applicable$/;

/** Gap lists grouped by the component they belong to. */
function byComponent(data: EstimateResponse, gaps: Gap[]) {
  const groups = new Map<string, Gap[]>();
  for (const gap of gaps) {
    const owners = gap.components?.length ? gap.components : ["other"];
    for (const owner of owners) {
      groups.set(owner, [...(groups.get(owner) ?? []), gap]);
    }
  }
  return [...groups.entries()].map(([key, items]) => {
    const component = data.components.find((item) => item.key === key);
    return { key, label: component ? shortLabel(component) : "Other", items };
  });
}

export default function Coverage({ data }: { data: EstimateResponse }) {
  const { missing_components, blocking, optional } = data.gaps;
  return (
    <div className="space-y-4 text-sm">
      {missing_components.length > 0 && (
        <section>
          <h4 className="font-medium">No estimate at all</h4>
          <p className="text-xs text-muted">Shown as Unknown and left out of the modeled amount.</p>
          <ul className="mt-1 list-disc pl-5">
            {missing_components.map((gap) => (
              <li key={gap.id}>{gap.label}</li>
            ))}
          </ul>
        </section>
      )}
      {blocking.length > 0 && (
        <section>
          <h4 className="font-medium">Not modeled inside estimated components</h4>
          <p className="text-xs text-muted">These keep the result partial.</p>
          <dl className="mt-1 space-y-1.5">
            {byComponent(data, blocking).map((group) => (
              <div key={group.key}>
                <dt className="text-muted">{group.label}</dt>
                <dd>{group.items.map((gap) => gap.label).join("; ")}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
      {optional.length > 0 && (
        <section>
          <h4 className="font-medium">Also not counted (the estimator treats these as optional)</h4>
          <dl className="mt-1 space-y-1.5">
            {byComponent(data, optional).map((group) => (
              <div key={group.key}>
                <dt className="text-muted">{group.label}</dt>
                <dd>{group.items.map((gap) => gap.label).join("; ")}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
      <section>
        <h4 className="font-medium">What each estimate counts</h4>
        <p className="text-xs text-muted">The items each component's estimate says it covers, as returned by the estimator.</p>
        <dl className="mt-1 space-y-1.5">
          {data.components.map((component) => (
            <div key={component.key}>
              <dt className="text-muted">
                {shortLabel(component)}
                {component.source && <span className="text-xs"> · source: {component.source}</span>}
              </dt>
              <dd className="text-xs">
                {component.value_bytes === null
                  ? "No estimate."
                  : component.coverage.length
                    ? component.coverage.map((item, index) => (
                        <span key={item}>
                          {index > 0 && "; "}
                          {NOT_APPLICABLE.test(item) ? (
                            // Listed by the estimator for completeness; it does not apply here.
                            <span className="italic text-muted" title="Listed by the estimator; does not apply to this configuration">
                              {humanize(item.replace(NOT_APPLICABLE, ""))} (n/a)
                            </span>
                          ) : (
                            humanize(item)
                          )}
                        </span>
                      ))
                    : "No coverage items returned."}
                {(component.overlap_risk ?? []).length > 0 && (
                  <span className="block text-warn">May overlap with: {component.overlap_risk.map(humanize).join("; ")}</span>
                )}
              </dd>
            </div>
          ))}
        </dl>
      </section>
      <p className="text-xs text-muted">
        The modeled amount is not a lower bound or a measurement; it can also contain conservative or overlapping
        terms.
      </p>
    </div>
  );
}
