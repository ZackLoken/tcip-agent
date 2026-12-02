/**
 * The front door. Lists the workspace's projects by their own records (display name, site) and
 * opens one: the human never browses the filesystem for two roots. Opening a project makes it the
 * backend's open project; a date/subject/model can be picked per project. The chosen project and
 * an open in flight live in the store, so they survive the picker being replaced when the
 * name field's draft is committed (Enter or Open). The project the backend already holds open is
 * preselected unless a project is already chosen. Project
 * creation is agent-driven.
 */

import { useEffect, useId, useRef, useState } from "react";

import { api } from "@/api/client";
import { messageOf, readRefusalText } from "@/api/http";
import { type ProjectsListing, READ, type ReadProject, UNREAD } from "@/api/types.generated";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { CommandButton } from "@/components/MenuButton";
import { NotificationItem } from "@/components/Notifications";
import { SeasonRail } from "@/components/SeasonRail";
import { UNSET_GLYPH } from "@/lib/glyphs";
import {
  bucketsForDate,
  choiceForDate,
  defaultDate,
  openKey,
  startOpen,
  subjectsForDate,
} from "@/lib/openProject";
import { forgetRecentProject } from "@/lib/recentProjects";
import { useStore } from "@/store";
import { isAnnotatorName, selectAnnotatorNamed } from "@/store/slices/user";

function selectCard(p: ReadProject) {
  const { patchOpenChoice, releaseNotification } = useStore.getState();
  const d = defaultDate(p.tree.captures);
  patchOpenChoice({
    projectId: p.record.id,
    date: d,
    ...choiceForDate(p.tree, d, { subject: null, bucket: null }),
  });
  releaseNotification(openKey(p.record.id));
}

function RemovalDialog({
  project,
  onClose,
  onRemoved,
}: {
  project: ReadProject;
  onClose: () => void;
  onRemoved: () => void;
}) {
  const user = useStore((s) => s.user);
  const nameFieldId = useId();
  const [confirmText, setConfirmText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const { id, display_name: name } = project.record;

  async function confirmRemoval() {
    setSubmitting(true);
    setSubmitError(null);
    try {
      const res = await api.projects.remove({ id, confirm_name: confirmText, user });
      const { raiseNotification } = useStore.getState();
      const context = { project: id, target: name };
      try {
        forgetRecentProject(id);
      } catch (e) {
        raiseNotification({
          kind: "notice",
          level: "warning",
          text: {
            sentence: `Removed, but the recent projects list was not updated: ${messageOf(e)}`,
          },
          context,
        });
      }
      if (useStore.getState().openProject?.id === id) useStore.getState().clearDataset();
      raiseNotification({
        kind: "notice",
        level: "info",
        text: { sentence: `Removed ${name}. Archived as ${res.archive_name}.` },
        context,
      });
      onRemoved();
    } catch (e) {
      setSubmitError(messageOf(e));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <ConfirmDialog heading={`Remove ${name}`} onClose={onClose} busy={submitting}>
      <div className="flex flex-col gap-3 text-[13px]">
        {submitError && (
          <p className="tcip-problem" aria-live="polite">
            {submitError}
          </p>
        )}
        <p className="text-tcip-muted">{name} is archived, not deleted.</p>
        <label className="flex flex-col gap-1" htmlFor={nameFieldId}>
          <span className="tcip-label">Type the project name to confirm</span>
          <input
            id={nameFieldId}
            className="tcip-input"
            value={confirmText}
            onChange={(e) => setConfirmText(e.target.value)}
            autoComplete="off"
            spellCheck={false}
          />
        </label>
        <div className="flex gap-2">
          <button
            className="tcip-btn-primary flex-1"
            disabled={confirmText !== name || submitting}
            onClick={() => void confirmRemoval()}
          >
            {submitting ? "Removing…" : "Remove"}
          </button>
          <button className="tcip-btn flex-1" onClick={onClose}>
            Cancel
          </button>
        </div>
      </div>
    </ConfirmDialog>
  );
}

function RenameDialog({
  project,
  onClose,
  onRenamed,
}: {
  project: ReadProject;
  onClose: () => void;
  onRenamed: () => void;
}) {
  const user = useStore((s) => s.user);
  const newNameFieldId = useId();
  const [newName, setNewName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const { id, display_name: name } = project.record;
  const canConfirm = newName.trim().length > 0 && newName.trim() !== name && !submitting;

  async function confirmRename() {
    setSubmitting(true);
    setSubmitError(null);
    try {
      await api.projects.rename({ id, display_name: newName, user });
      onRenamed();
    } catch (e) {
      setSubmitError(messageOf(e));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <ConfirmDialog heading={`Rename ${name}`} onClose={onClose} busy={submitting}>
      <div className="flex flex-col gap-3 text-[13px]">
        {submitError && (
          <p className="tcip-problem" aria-live="polite">
            {submitError}
          </p>
        )}
        <label className="flex flex-col gap-1" htmlFor={newNameFieldId}>
          <span className="tcip-label">New name</span>
          <input
            id={newNameFieldId}
            className="tcip-input"
            value={newName}
            onChange={(e) => {
              setNewName(e.target.value);
              setSubmitError(null);
            }}
            autoComplete="off"
            spellCheck={false}
          />
        </label>
        <div className="flex gap-2">
          <button
            className="tcip-btn-primary flex-1"
            disabled={!canConfirm}
            onClick={() => void confirmRename()}
          >
            {submitting ? "Renaming…" : "Rename"}
          </button>
          <button className="tcip-btn flex-1" onClick={onClose}>
            Cancel
          </button>
        </div>
      </div>
    </ConfirmDialog>
  );
}

/** How long after a listing read answers the next one starts while the picker is shown, so a
 *  project the agent creates appears without a reload; the owner's figure. */
export const LISTING_REFRESH_MS = 2000;

/** Why Open cannot open a project now, or null when it can: one opening already, no name entered
 *  yet, or the project is the open one and holds no images. */
function openRefusal(opening: boolean, named: boolean, nothingToOpen: boolean): string | null {
  if (opening) return "A project is opening.";
  if (!named) return "Enter your name above to open a project.";
  if (nothingToOpen) {
    return "This project is open and has no images yet. Ask the agent in the terminal to add images.";
  }
  return null;
}

function relativeTime(epochSeconds: number): string {
  const deltaMs = Date.now() - epochSeconds * 1000;
  const mins = Math.round(deltaMs / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const hrs = Math.round(mins / 60);
  if (hrs < 24) return `${hrs} hr ago`;
  const days = Math.round(hrs / 24);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}

export function ProjectPicker() {
  const user = useStore((s) => s.user);
  const setUser = useStore((s) => s.setUser);
  const annotatorNamed = useStore(selectAnnotatorNamed);
  const annotatorHintId = useId();
  // The field is a draft: only a committed name (Enter, or Open) reaches the store.
  const [draft, setDraft] = useState(user);
  const draftNamed = isAnnotatorName(draft);
  const [listing, setListing] = useState<ProjectsListing | null>(null);
  const projects = listing?.projects ?? null;
  const [loadError, setLoadError] = useState<string | null>(null);
  const { projectId: selected, date, subject, bucket } = useStore((s) => s.openChoice);
  const opening = useStore((s) => s.opening !== null);
  const patchOpenChoice = useStore((s) => s.patchOpenChoice);
  const [removalTarget, setRemovalTarget] = useState<ReadProject | null>(null);
  const [renameTarget, setRenameTarget] = useState<ReadProject | null>(null);
  const annotatorFieldRef = useRef<HTMLInputElement | null>(null);

  function commitName() {
    setUser(draft);
  }

  function chooseDate(p: ReadProject, newDate: string | null) {
    patchOpenChoice({ date: newDate, ...choiceForDate(p.tree, newDate, { subject, bucket }) });
  }

  function showListing(res: ProjectsListing) {
    setListing(res);
    setLoadError(null);
  }

  const listingRead = useRef<Promise<ProjectsListing | null> | null>(null);

  /** Read the listing and show it, joining the read already in flight rather than issuing
   *  another; resolves with the listing, or null once the read failed and its message is shown. */
  function refetch(): Promise<ProjectsListing | null> {
    listingRead.current ??= api.projects
      .list()
      .then((res) => {
        showListing(res);
        return res;
      })
      .catch((e) => {
        setLoadError(messageOf(e));
        return null;
      })
      .finally(() => {
        listingRead.current = null;
      });
    return listingRead.current;
  }

  useEffect(() => {
    let canceled = false;
    let timer: number | undefined;
    let first = true;
    function loop() {
      void refetch().then((res) => {
        if (canceled) return;
        if (first && res) {
          // The backend's open project is preselected; nothing opens until the person does.
          const open = res.projects
            .filter((p) => p.kind === READ)
            .find((p) => p.record.id === res.open_id);
          if (open && !useStore.getState().openChoice.projectId) selectCard(open);
        }
        first = false;
        timer = window.setTimeout(loop, LISTING_REFRESH_MS);
      });
    }
    loop();
    return () => {
      canceled = true;
      window.clearTimeout(timer);
    };
    // Run once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="h-full w-full overflow-auto bg-linear-to-b from-tcip-bg to-[#181a12] p-6 flex justify-center">
      <div className="w-full max-w-3xl flex flex-col gap-5">
        <h1 className="text-xl font-semibold text-tcip-fg">Open a project</h1>

        <div className="flex flex-col gap-1">
          <label className="flex flex-col gap-1">
            <span className="tcip-label">Your name</span>
            <input
              ref={annotatorFieldRef}
              type="text"
              className="tcip-input max-w-xs"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && draftNamed) commitName();
              }}
              spellCheck={false}
              autoComplete="off"
              aria-invalid={!annotatorNamed}
              aria-describedby={annotatorNamed ? undefined : annotatorHintId}
            />
          </label>
          {!annotatorNamed && (
            <span id={annotatorHintId} className="text-tcip-muted">
              Enter your name.
            </span>
          )}
        </div>

        {loadError && (
          <div className="tcip-panel p-4 text-[13px] tcip-problem">
            Could not load projects. {loadError}
          </div>
        )}

        {projects && projects.length === 0 && (
          <div className="tcip-panel p-6 text-tcip-muted">No projects.</div>
        )}

        {projects && projects.length > 0 && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {projects.map((p, index) => {
              if (p.kind === UNREAD) {
                return (
                  <div key={p.root} className="tcip-panel p-4 flex flex-col gap-1 text-[13px]">
                    <span className="font-mono text-tcip-fg truncate" title={p.root}>
                      {p.root}
                    </span>
                    <span className="tcip-problem">{readRefusalText(p.problem)}</span>
                  </div>
                );
              }
              const { record, tree } = p;
              const isSelected = record.id === selected;
              const isOpen = record.id === listing?.open_id;
              const noCaptures = tree.captures.length === 0;
              const nothingToOpen = isOpen && noCaptures;
              return (
                <div
                  key={record.id}
                  className={`tcip-panel p-4 flex flex-col gap-2 transition-colors ${
                    isSelected ? "border-tcip-accent" : "hover:border-tcip-border-hover"
                  }`}
                >
                  <button
                    type="button"
                    aria-pressed={isSelected}
                    aria-labelledby={`project-name-${index}`}
                    aria-describedby={`project-desc-${index}`}
                    className="flex flex-col gap-2 w-full text-left cursor-pointer focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-tcip-accent/70 focus-visible:ring-offset-1 focus-visible:ring-offset-tcip-bg"
                    onClick={() => selectCard(p)}
                  >
                    <span
                      id={`project-name-${index}`}
                      className="font-medium text-tcip-fg truncate"
                      title={record.display_name}
                    >
                      {record.display_name}
                    </span>
                    <div id={`project-desc-${index}`} className="contents">
                      {isOpen && (
                        <span className="tcip-badge bg-tcip-accent/20 text-tcip-accent self-start">
                          open
                        </span>
                      )}
                      <span className="text-[13px] text-tcip-muted truncate" title={record.site}>
                        {record.site}
                      </span>
                      {tree.label_problem && (
                        <span
                          className="text-[13px] tcip-problem truncate"
                          title={tree.label_problem}
                        >
                          {tree.label_problem}
                        </span>
                      )}
                      {typeof p.image_count !== "number" && (
                        <span
                          className="text-[13px] tcip-problem truncate"
                          title={p.image_count.problem}
                        >
                          {p.image_count.problem}
                        </span>
                      )}
                      {/* Signature: the project's captures across the season, each date labeled. */}
                      <SeasonRail
                        captures={tree.captures}
                        showLabels
                        active={isSelected ? date : null}
                        className="my-0.5"
                      />
                      <div className="text-[13px] text-tcip-muted flex flex-wrap gap-x-3 gap-y-0.5">
                        {typeof p.image_count === "number" && <span>{p.image_count} image(s)</span>}
                        <span>
                          {tree.captures.length} date
                          {tree.captures.length === 1 ? "" : "s"}
                        </span>
                        <span>
                          {tree.subjects.length} subject{tree.subjects.length === 1 ? "" : "s"}
                        </span>
                        <span>{Object.values(tree.buckets_by_date).flat().length} bucket(s)</span>
                      </div>
                      <span className="text-[12px] text-tcip-muted">
                        Updated {relativeTime(p.modified)}
                      </span>
                    </div>
                  </button>

                  {isSelected && (
                    <div className="flex flex-col gap-2 pt-2 mt-1 border-t border-tcip-border">
                      <div className="grid grid-cols-3 gap-2">
                        <label className="flex flex-col gap-1">
                          <span className="tcip-label">Date</span>
                          <select
                            className="tcip-select"
                            value={date ?? ""}
                            onChange={(e) => chooseDate(p, e.target.value || null)}
                          >
                            {noCaptures && <option value="">no dates</option>}
                            {tree.captures.map(({ name }) => (
                              <option key={name} value={name}>
                                {name}
                              </option>
                            ))}
                          </select>
                        </label>
                        <label className="flex flex-col gap-1">
                          <span className="tcip-label">Subject</span>
                          <select
                            className="tcip-select"
                            value={subject ?? ""}
                            onChange={(e) => patchOpenChoice({ subject: e.target.value || null })}
                          >
                            <option
                              value=""
                              aria-label={
                                subjectsForDate(tree, date).length ? "no subject chosen" : undefined
                              }
                            >
                              {subjectsForDate(tree, date).length ? UNSET_GLYPH : "none"}
                            </option>
                            {subjectsForDate(tree, date).map((t) => (
                              <option key={t} value={t}>
                                {t}
                              </option>
                            ))}
                          </select>
                        </label>
                        <label className="flex flex-col gap-1">
                          <span className="tcip-label">Predictions</span>
                          <select
                            className="tcip-select"
                            value={bucket ?? ""}
                            onChange={(e) => patchOpenChoice({ bucket: e.target.value || null })}
                          >
                            <option
                              value=""
                              aria-label={
                                bucketsForDate(tree, date).length
                                  ? "no predictions chosen"
                                  : undefined
                              }
                            >
                              {bucketsForDate(tree, date).length ? UNSET_GLYPH : "none"}
                            </option>
                            {bucketsForDate(tree, date).map((name) => (
                              <option key={name} value={name}>
                                {name}
                              </option>
                            ))}
                          </select>
                        </label>
                      </div>
                      <NotificationItem
                        placement="in place"
                        entryKey={openKey(record.id)}
                        afterDismiss={() => document.getElementById(`open-${index}`)?.focus()}
                      />
                      <div className="flex items-center gap-2 flex-wrap">
                        <CommandButton
                          id={`open-${index}`}
                          className="tcip-btn-primary flex-1"
                          disabledReason={openRefusal(opening, draftNamed, nothingToOpen)}
                          onClick={() => {
                            commitName();
                            void startOpen(p, date, subject, bucket).then(refetch);
                          }}
                        >
                          {opening ? "Opening…" : "Open"}
                        </CommandButton>
                        <fieldset disabled={!annotatorNamed} className="contents">
                          <button
                            type="button"
                            className="tcip-btn"
                            onClick={() => setRenameTarget(p)}
                          >
                            Rename…
                          </button>
                          <button
                            type="button"
                            className="tcip-btn"
                            onClick={() => setRemovalTarget(p)}
                          >
                            Remove…
                          </button>
                        </fieldset>
                      </div>
                      {openRefusal(opening, draftNamed, nothingToOpen) && (
                        <span aria-hidden="true" className="text-[13px] text-tcip-muted">
                          {openRefusal(opening, draftNamed, nothingToOpen)}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {!projects && !loadError && <div className="text-tcip-muted">Loading projects…</div>}

        {projects && (
          <p className="text-tcip-muted">The agent creates projects. Ask it in the terminal.</p>
        )}
      </div>

      {renameTarget && (
        <RenameDialog
          project={renameTarget}
          onClose={() => setRenameTarget(null)}
          onRenamed={() => {
            setRenameTarget(null);
            void refetch();
          }}
        />
      )}

      {removalTarget && (
        <RemovalDialog
          project={removalTarget}
          onClose={() => setRemovalTarget(null)}
          onRemoved={() => {
            setRemovalTarget(null);
            // The dialog's unmount hands focus to the removed card's still-mounted button; the
            // listing update drops it to the body, and only then does it move to a survivor.
            void refetch().then(() => {
              if (document.activeElement === document.body) annotatorFieldRef.current?.focus();
            });
          }}
        />
      )}
    </div>
  );
}
