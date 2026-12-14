interface Stage {
  id: string;
  label: string;
  status: string;
  style: string;
}

export function StageNavigation({ stages, selected, onSelect }: {
  stages: Stage[]; selected: number; onSelect: (index: number) => void;
}) {
  return <ol aria-label="Deployment stages" className="mt-4 flex flex-col md:flex-row md:overflow-x-auto">
    {stages.map((stage, index) => <li key={stage.id} className="relative flex min-w-0 flex-1 md:min-w-28">
      {index < stages.length - 1 && <span aria-hidden="true" className="absolute bottom-0 left-[1.35rem] top-10 w-px bg-line md:bottom-auto md:left-1/2 md:right-[-50%] md:top-[1.35rem] md:h-px md:w-auto" />}
      <button type="button" aria-current={selected === index ? "step" : undefined}
        onClick={() => onSelect(index)} className="relative z-10 flex w-full items-center gap-3 bg-canvas py-2 pr-2 text-left md:flex-col md:px-1 md:text-center">
        <span className={"flex h-11 w-11 shrink-0 items-center justify-center rounded-full border text-sm font-semibold " + stage.style}>{index + 1}</span>
        <span className="min-w-0"><span className="block text-sm font-medium">{stage.label}</span>
          <span className="block text-xs text-muted">{stage.status}</span></span>
      </button>
    </li>)}
  </ol>;
}
