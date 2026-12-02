import type { OperatingPoint, ServedFlag } from "@/api/types.generated";
import { FlagPanel } from "@/components/annotate/FlagPanel";
import { CommandButton } from "@/components/MenuButton";
import { Stepper } from "@/components/Stepper";
import { ANNOTATE_KEYS } from "@/lib/annotateKeys";
import {
  itemName,
  STEP_SCOPE_WORDS,
  STEP_SCOPES,
  type ItemFilters,
  type ReviewItem,
  type StepScope,
} from "@/lib/reviewItems";
import { MATCH_HINTS, MATCH_TYPES, MATCH_WORDS, type MatchType } from "@/lib/symbology";

/** A review source the strip offers: the bucket it is published under and its name for a person. */
export interface ReviewSource {
  bucket: string;
  name: string;
}

/** The review strip at the window's foot: at its left the review source drawn, chosen from
 *  `sources` or none, with the confidence floor while the source's proposals carry scores and the
 *  match filter while it is drawn; at its center the decide group, Flag, Accept all, Accept, Edit
 *  and Reject; at its right the item stepper with the scope it steps through, each scope naming
 *  how many items it holds. */
export function ReviewStrip({
  sources,
  source,
  onSource,
  reviewing,
  scored,
  sourceEmpty,
  operatingPoint,
  filters,
  onFilters,
  scope,
  onScope,
  canAccept,
  canReject,
  flagRefusal,
  scopeCounts,
  flagCount,
  focused,
  position,
  total,
  onStep,
  onJump,
  onAccept,
  acceptAllCount,
  onAcceptAll,
  onEdit,
  onReject,
  flags,
  flagsOpen,
  onFlagsOpen,
  onFlag,
  onResolve,
}: {
  /** The sources this photo offers, the one chosen among them. */
  sources: ReviewSource[];
  /** The bucket of the source chosen, or null while none is. */
  source: string | null;
  onSource: (bucket: string | null) => void;
  /** Whether the source's proposals are on the canvas now: chosen, shown, and served for this
   *  image. */
  reviewing: boolean;
  /** Whether the drawn proposals carry scores, so a confidence floor can keep some. */
  scored: boolean;
  /** Whether the source chosen holds no proposal on this image. */
  sourceEmpty: boolean;
  /** The source's validated operating point, or the reason it has none; null until served. */
  operatingPoint: OperatingPoint | null;
  filters: ItemFilters;
  onFilters: (next: ItemFilters) => void;
  scope: StepScope;
  onScope: (next: StepScope) => void;
  /** Whether an accept, or a reject, has an item to act on. */
  canAccept: boolean;
  canReject: boolean;
  /** Why Flag cannot act now; null while it can. */
  flagRefusal: string | null;
  /** How many items each scope steps through, of those the filters leave. */
  scopeCounts: Record<StepScope, number>;
  /** The image's open flags. */
  flagCount: number;
  focused: ReviewItem | null;
  position: number;
  total: number;
  onStep: (delta: number) => void;
  onJump: (oneBased: number) => void;
  onAccept: () => void;
  /** How many undecided proposals of the source the canvas shows, which Accept all accepts. */
  acceptAllCount: number;
  onAcceptAll: () => void;
  onEdit: () => void;
  onReject: () => void;
  /** The open flags on the focused item, or on the image as a whole when nothing is focused. */
  flags: ServedFlag[];
  flagsOpen: boolean;
  onFlagsOpen: (open: boolean) => void;
  onFlag: (text: string) => Promise<boolean>;
  onResolve: (id: string, reply: string) => void;
}) {
  const K = ANNOTATE_KEYS;
  return (
    <div className="grid min-h-9 shrink-0 grid-cols-[1fr_auto_1fr] items-center gap-3 border-t border-tcip-border bg-tcip-panel px-3 py-0.5 text-[13px]">
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
        <label className="flex min-w-0 items-center gap-1.5 text-tcip-muted">
          Source
          <select
            aria-label="Review source"
            className="tcip-select h-7 min-w-0 max-w-[18rem]"
            value={source ?? ""}
            onChange={(e) => onSource(e.target.value || null)}
            title="The proposals drawn for review: one staged set or model, or none"
          >
            <option value="">None</option>
            {sources.map(({ bucket, name }) => (
              <option key={bucket} value={bucket}>
                {name}
              </option>
            ))}
          </select>
        </label>
        {sourceEmpty && <span className="text-tcip-muted">Nothing on this image</span>}
        {reviewing && scored && (
          <label
            className="flex items-center gap-1.5 text-tcip-muted"
            title={
              operatingPoint?.kind === "conf_admitted"
                ? `Validated operating point ${operatingPoint.conf.toFixed(2)}`
                : "No validated operating point"
            }
          >
            Confidence
            <input
              type="number"
              aria-label="Confidence floor"
              className="tcip-input h-7 w-16"
              min={0}
              max={1}
              step={0.01}
              value={filters.confidence ?? ""}
              onChange={(e) =>
                onFilters({
                  ...filters,
                  confidence: e.target.value === "" ? null : Number(e.target.value),
                })
              }
            />
          </label>
        )}
        {reviewing && (
          <label
            className="flex items-center gap-1.5 text-tcip-muted"
            title={filters.match === "all" ? undefined : MATCH_HINTS[filters.match]}
          >
            Show
            <select
              aria-label="Show"
              className="tcip-select h-7"
              value={filters.match}
              onChange={(e) =>
                onFilters({ ...filters, match: e.target.value as MatchType | "all" })
              }
            >
              <option value="all">all</option>
              {MATCH_TYPES.map((match) => (
                <option key={match} value={match} title={MATCH_HINTS[match]}>
                  {MATCH_WORDS[match]}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div className="relative flex items-center gap-1.5" role="group" aria-label="Decide">
        <CommandButton
          className="tcip-btn h-7 text-[13px]"
          aria-expanded={flagsOpen && flagRefusal === null}
          disabledReason={flagRefusal}
          onClick={() => onFlagsOpen(!flagsOpen)}
          title={`${K.flag.desc} (${K.flag.label})`}
        >
          Flag{flagCount > 0 ? ` (${flagCount})` : ""}
        </CommandButton>
        {flagsOpen && flagRefusal === null && (
          <FlagPanel
            target={itemName(focused) ?? "this image"}
            flags={flags}
            onRaise={onFlag}
            onResolve={onResolve}
            onClose={() => onFlagsOpen(false)}
          />
        )}
        {reviewing && (
          <CommandButton
            className="tcip-btn h-7 text-[13px]"
            disabledReason={acceptAllCount > 0 ? null : "Every proposal shown is decided"}
            onClick={onAcceptAll}
            title="Accept every undecided proposal of the source shown on this image"
          >
            {acceptAllCount > 0 ? `Accept all (${acceptAllCount})` : "Accept all"}
          </CommandButton>
        )}
        <CommandButton
          className="tcip-btn h-7 text-[13px]"
          disabledReason={canAccept ? null : "Nothing on this image waits to be accepted"}
          onClick={onAccept}
          title={`${K.accept.desc} (${K.accept.label})`}
        >
          Accept
        </CommandButton>
        {reviewing && (
          <CommandButton
            className="tcip-btn h-7 text-[13px]"
            disabledReason={focused?.kind === "proposal" ? null : "Select a proposal to edit it"}
            onClick={onEdit}
            title={`${K.edit.desc} (${K.edit.label})`}
          >
            Edit
          </CommandButton>
        )}
        <CommandButton
          className="tcip-btn h-7 text-[13px]"
          disabledReason={canReject ? null : "Nothing on this image waits to be rejected"}
          onClick={onReject}
          title={`${K.reject.desc} (${K.reject.label})`}
        >
          Reject
        </CommandButton>
      </div>

      <div className="flex min-w-0 flex-wrap items-center justify-end gap-x-3 gap-y-1">
        <Stepper
          label="Item"
          noun="item"
          name={itemName(focused)}
          position={position}
          total={total}
          canPrev={total > 0}
          canNext={total > 0}
          onStep={onStep}
          onJump={onJump}
        />
        <label className="flex items-center gap-1.5 text-tcip-muted">
          Review
          <select
            aria-label="Review"
            className="tcip-select h-7 text-[13px]"
            value={scope}
            onChange={(e) => onScope(e.target.value as StepScope)}
          >
            {STEP_SCOPES.map((s) => (
              <option key={s} value={s}>
                {`${STEP_SCOPE_WORDS[s]} (${scopeCounts[s]})`}
              </option>
            ))}
          </select>
        </label>
      </div>
    </div>
  );
}
