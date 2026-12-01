import { useRef, useState } from "react";

/** The widest a narrow stepper shows its entry's name, in pixels. Provisional: set by eye so a
 *  few characters of a file name still read beside the stepper's controls. */
const NARROW_NAME_PX = 72;

/** A stepper over a list: its label, the current entry's name, a previous button, a position
 *  entry that jumps on Enter, the total and a next button. The image stepper and the item
 *  stepper are both this component, so they read and work the same way. The name is truncated,
 *  further while `narrow`, its full text on hover and in what assistive technology reads. */
export function Stepper({
  label,
  noun,
  name,
  narrow = false,
  position,
  total,
  canPrev,
  canNext,
  onStep,
  onJump,
}: {
  /** The visible label beside the stepper. */
  label: string;
  /** The singular noun the controls are named by ("Previous image", "Item position"). */
  noun: string;
  /** The current entry's name, shown truncated; nothing when there is none. */
  name: string | null;
  /** Whether the name is held to `NARROW_NAME_PX`, so the stepper takes less of its row. */
  narrow?: boolean;
  /** 1-based; 0 when nothing is current. */
  position: number;
  total: number;
  canPrev: boolean;
  canNext: boolean;
  onStep: (delta: number) => void;
  onJump: (oneBased: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const Noun = noun.charAt(0).toUpperCase() + noun.slice(1);
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5">
      <span className="tcip-label">{label}</span>
      {name !== null && (
        <span
          className="max-w-[150px] truncate font-mono text-[13px] text-tcip-fg"
          style={narrow ? { maxWidth: NARROW_NAME_PX } : undefined}
          title={name}
        >
          {name}
        </span>
      )}
      <button
        className="tcip-btn text-[13px]"
        onClick={() => onStep(-1)}
        disabled={!canPrev}
        aria-label={`Previous ${noun}`}
      >
        ◀
      </button>
      <input
        ref={inputRef}
        aria-label={`${Noun} position`}
        title={`${Noun} position: type a number and press Enter to jump`}
        className="tcip-input w-10 text-center font-mono text-[13px]"
        value={draft ?? (position > 0 ? String(position) : "")}
        onChange={(e) => setDraft(e.target.value.replace(/[^0-9]/g, ""))}
        onFocus={() => setDraft(String(position || 1))}
        onBlur={() => setDraft(null)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            const num = parseInt(draft ?? "", 10);
            if (!Number.isNaN(num)) onJump(num);
            setDraft(null);
            inputRef.current?.blur();
          } else if (e.key === "Escape") {
            setDraft(null);
            inputRef.current?.blur();
          }
        }}
      />
      <span className="font-mono text-[13px] tabular-nums text-tcip-muted">/ {total}</span>
      <button
        className="tcip-btn text-[13px]"
        onClick={() => onStep(1)}
        disabled={!canNext}
        aria-label={`Next ${noun}`}
      >
        ▶
      </button>
    </div>
  );
}
