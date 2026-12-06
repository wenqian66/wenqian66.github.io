import { useId, useState, type RefObject } from "react";
import type { ApiError } from "../../lib/fitApi";

/*
 * Optional Hugging Face token for gated or private repositories.
 *
 * The value lives only in the calculator's React state: it is never written
 * to localStorage, sessionStorage, cookies, the URL or any saved/exported
 * state, and it is gone when the page reloads or the visitor clicks Clear.
 * The input has no `name`, so it is never part of a form submission.
 */
export default function HubTokenField({
  open,
  onToggle,
  value,
  onChange,
  onClear,
  error,
  modelPage,
  inputRef,
}: {
  open: boolean;
  onToggle: (open: boolean) => void;
  value: string;
  onChange: (value: string) => void;
  onClear: () => void;
  error?: string;
  /** Hub page of the model named in the form, when the id is well formed. */
  modelPage: string | null;
  inputRef: RefObject<HTMLInputElement | null>;
}) {
  const [visible, setVisible] = useState(false);
  const panelId = useId();
  const inputId = useId();
  const helpId = useId();
  const errorId = useId();
  const set = value.trim() !== "";

  return (
    <div className="mt-2 rounded border border-line">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => onToggle(!open)}
        className="flex min-h-9 w-full items-center justify-between gap-2 px-3 text-left text-sm"
      >
        <span className="font-medium">Hugging Face token (optional)</span>
        <span className="text-xs text-muted">
          {set ? "Token set · sent with Load model and Estimate" : "For gated or private models"}{" "}
          <span aria-hidden="true">{open ? "▾" : "▸"}</span>
        </span>
      </button>
      {open && (
        <div id={panelId} className="border-t border-line px-3 pb-3 pt-2">
          <label htmlFor={inputId} className="sr-only">
            Hugging Face token (optional)
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={inputRef}
              id={inputId}
              type={visible ? "text" : "password"}
              value={value}
              placeholder="hf_…"
              autoComplete="off"
              autoCapitalize="off"
              autoCorrect="off"
              spellCheck={false}
              data-1p-ignore=""
              data-lpignore="true"
              onChange={(event) => onChange(event.target.value)}
              aria-invalid={Boolean(error)}
              aria-describedby={`${helpId}${error ? ` ${errorId}` : ""}`}
              className={`min-w-0 flex-1 rounded border bg-panel px-3 py-2 font-mono text-sm outline-none focus:border-accent ${
                error ? "border-bad" : "border-line"
              }`}
            />
            <button
              type="button"
              onClick={() => setVisible((current) => !current)}
              aria-pressed={visible}
              disabled={!value}
              className="min-h-9 rounded border border-line px-3 text-sm hover:border-accent disabled:opacity-50"
            >
              {visible ? "Hide" : "Show"}
            </button>
            <button
              type="button"
              onClick={() => {
                setVisible(false);
                onClear();
              }}
              disabled={!value}
              className="min-h-9 rounded border border-line px-3 text-sm hover:border-accent disabled:opacity-50"
            >
              Clear
            </button>
          </div>
          {error && (
            <p id={errorId} className="mt-1 text-xs text-bad">
              {error}
            </p>
          )}
          <div id={helpId} className="mt-2 space-y-1 text-xs text-muted">
            <p>
              For gated or private models. Use a token with read access to this repository. For gated models, your
              account must first accept the model terms or receive access approval.
            </p>
            <p>
              The token is sent to this calculator's backend with Load model and Estimate, which uses it only to read
              this repository's metadata (config and checkpoint headers) from Hugging Face. It is kept in this page's
              memory only, not saved in your browser or by the service, and is forgotten when you click Clear or
              leave the page. Public models need no token.
            </p>
            <p className="flex flex-wrap gap-x-3">
              <a
                href="https://huggingface.co/settings/tokens"
                target="_blank"
                rel="noopener noreferrer"
                className="text-accent underline underline-offset-2"
              >
                Create or manage tokens
              </a>
              {modelPage && (
                <a href={modelPage} target="_blank" rel="noopener noreferrer" className="text-accent underline underline-offset-2">
                  This model on Hugging Face
                </a>
              )}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

const ACCESS_TITLES: Record<string, string> = {
  access_required: "Access required",
  gated_access_not_granted: "No access to this gated model",
  authentication_rejected: "Token rejected",
  token_permission_denied: "Token not allowed for this repository",
  repository_unavailable: "Repository unavailable",
};

/** True for Hugging Face access outcomes (as opposed to model support). */
export function isAccessError(error: ApiError): boolean {
  return error.code === "repository_access";
}

/**
 * A Hugging Face access error: what happened, a link to the model page (to
 * accept terms or request access) and a way to add or change the token.
 * Access is not model support: an accessible model may still be refused later.
 */
export function AccessError({ error, onEditToken }: { error: ApiError; onEditToken: () => void }) {
  const gated = error.reason === "access_required" || error.reason === "gated_access_not_granted";
  return (
    <div>
      <p className="font-medium text-bad">{ACCESS_TITLES[error.reason ?? ""] ?? "Repository access"}</p>
      <p className="mt-1">{error.message}</p>
      <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
        {error.modelPage && (
          <a href={error.modelPage} target="_blank" rel="noopener noreferrer" className="text-accent underline underline-offset-2">
            {gated ? "Open the model page to accept the terms or request access" : "Open the model page"}
          </a>
        )}
        <button type="button" onClick={onEditToken} className="min-h-8 text-accent underline underline-offset-2">
          {error.tokenSupplied ? "Change the token" : "Add a token"}
        </button>
      </p>
      {error.reason && <p className="mt-1 font-mono text-[11px] text-muted">{error.reason}</p>}
    </div>
  );
}
