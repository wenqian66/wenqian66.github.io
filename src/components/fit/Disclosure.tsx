import { useId, useState, type ReactNode } from "react";

interface Props {
  title: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  level?: "section" | "inline";
  /** Controlled mode: pass both. */
  open?: boolean;
  onToggle?: (open: boolean) => void;
  id?: string;
}

/** Expandable region built from an ordinary button. */
export default function Disclosure({ title, children, defaultOpen = false, level = "section", open, onToggle, id }: Props) {
  const [ownOpen, setOwnOpen] = useState(defaultOpen);
  const isOpen = open ?? ownOpen;
  const panelId = useId();
  const toggle = () => {
    if (onToggle) onToggle(!isOpen);
    else setOwnOpen(!isOpen);
  };
  return (
    <div id={id} className={level === "section" ? "scroll-mt-4 border-t border-line" : ""}>
      <button
        type="button"
        aria-expanded={isOpen}
        aria-controls={panelId}
        onClick={toggle}
        className={
          level === "section"
            ? "flex min-h-11 w-full items-center justify-between gap-3 py-3 text-left text-sm font-medium hover:text-accent"
            : "inline-flex min-h-8 items-center gap-1 text-sm text-accent hover:underline"
        }
      >
        <span>{title}</span>
        <span aria-hidden="true" className={`transition-transform ${isOpen ? "rotate-90" : ""}`}>
          ▸
        </span>
      </button>
      <div id={panelId} hidden={!isOpen} className={level === "section" ? "pb-4" : "pt-1"}>
        {isOpen ? children : null}
      </div>
    </div>
  );
}
