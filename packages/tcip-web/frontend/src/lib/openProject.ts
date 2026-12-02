/**
 * Opening a workspace project: making it the backend's open project, then pointing the GUI at a
 * dataset inside it (the project's own tree) via /dataset/select.
 */

import { api } from "@/api/client";
import { messageOf } from "@/api/http";
import type { Capture, ReadProject, TreeContents } from "@/api/types.generated";
import { raiseLabelProblem } from "@/lib/labelProblem";
import { recordRecentProject } from "@/lib/recentProjects";
import { settleVisits } from "@/lib/sessionLifecycle";
import { useStore } from "@/store";
import type { OpenHold } from "@/store/slices/projectOpen";

/** The capture to open a project on by default: the last of `captures` a date names, else its
 *  last capture; null for none. */
export function defaultDate(captures: Capture[]): string | null {
  return (captures.filter((c) => c.date !== null).at(-1) ?? captures.at(-1))?.name ?? null;
}

let lastRequestId = 0;

/** The held open when it is the one with ``requestId``, else null: nothing has superseded it. */
export function heldOpen(requestId: number | null): OpenHold | null {
  const { opening } = useStore.getState();
  return opening !== null && opening.requestId === requestId ? opening : null;
}

/** The key a failed open of ``projectId`` stands on, which that project's card shows in place. */
export const openKey = (projectId: string): string => `open:${projectId}`;

/** Take the one open hold for ``projectId`` before any step of the open that waits, setting that
 *  project's failed open aside for this attempt; null when an open already holds it. */
export function takeOpenHold(projectId: string): number | null {
  const state = useStore.getState();
  if (state.opening !== null) return null;
  const requestId = ++lastRequestId;
  state.patchOpenStatus({ opening: { requestId, projectId } });
  state.setAsideNotification(openKey(projectId));
  return requestId;
}

/** Give up the hold ``requestId`` took, unless it was already released or superseded. */
export function releaseOpenHold(requestId: number): void {
  if (heldOpen(requestId)) useStore.getState().patchOpenStatus({ opening: null });
}

/** The open itself, as the committed person, once this page's visits are settled
 *  (:func:`settleVisits`, whose rejection leaves the open unsent). It stops, with nothing sent
 *  or applied after that point, as soon as its request is no longer the held one: before asking
 *  the backend to open, before selecting a dataset and again before adopting. An open it adopts
 *  resolves the project's ``openKey``. */
async function performOpen(
  requestId: number,
  p: ReadProject,
  date: string | null,
  subject: string | null,
  bucket: string | null,
): Promise<void> {
  // Snapshot the outgoing dataset's UI state before the open's broadcast can move it; the
  // restore for the new selection is defined once, below.
  useStore.getState().saveCurrentDatasetUi();
  await settleVisits();
  if (!heldOpen(requestId)) return;
  const { project } = await api.projects.open({
    id: p.record.id,
    user: useStore.getState().user,
  });
  if (!heldOpen(requestId)) return;
  const res =
    date !== null
      ? await api.dataset.select({ dataset_root: project.path, subject, date, bucket })
      : { selection: null, label_problem: null };
  if (!heldOpen(requestId)) return;
  try {
    recordRecentProject(project.id);
  } catch (e) {
    useStore.getState().raiseNotification({
      kind: "notice",
      level: "warning",
      text: { sentence: `Opened, but the recent projects list was not updated: ${messageOf(e)}` },
      context: { project: project.id, target: p.record.display_name },
    });
  }
  useStore.getState().applyRestoredDataset(res.selection, project);
  useStore.getState().resolveNotification(openKey(p.record.id));
  raiseLabelProblem(res.label_problem, project.id);
}

/** The one transition owner for opening ``p`` (a listed project whose record reads) on a capture, subject and bucket name (one ``bucketsForDate`` serves), as the
 *  committed person. A project
 *  holding no capture (``date`` null) opens with no dataset selected, and an open already in
 *  flight leaves this one unstarted. The open holds a request id in the store; a second choice
 *  of project or a snapshot adopting another project releases it, and a result from a request
 *  no longer held, success or failure, is dropped. A held failure is an entry for ``p`` standing
 *  on its ``openKey``, whose Retry starts this open again over the same arguments. An image
 *  visit the settlement stopped and no departure closed resumes counting when the open ends,
 *  whatever its outcome. */
export async function startOpen(
  p: ReadProject,
  date: string | null,
  subject: string | null,
  bucket: string | null,
): Promise<void> {
  const hold = heldOpen(takeOpenHold(p.record.id));
  if (!hold) return;
  const { requestId } = hold;
  try {
    await performOpen(requestId, p, date, subject, bucket);
  } catch (e) {
    if (!heldOpen(requestId)) return;
    useStore.getState().raiseNotification({
      kind: "failure",
      level: "error",
      text: { sentence: messageOf(e) },
      context: { project: p.record.id, target: p.record.display_name },
      key: openKey(p.record.id),
      action: { label: "Retry", run: () => void startOpen(p, date, subject, bucket) },
    });
  } finally {
    releaseOpenHold(requestId);
    useStore.getState().resumeSessionInterval();
  }
}

/** The subjects with labels on date ``d``; empty when nothing is labeled there or no date is
 *  chosen, so a selector never offers a choice that would open a blank canvas. */
export const subjectsForDate = (tree: TreeContents, d: string | null): string[] =>
  (d !== null && tree.subjects_by_date[d]) || [];

/** The names of the buckets published over date ``d``; empty when none is or no date is chosen. */
export const bucketsForDate = (tree: TreeContents, d: string | null): string[] =>
  (d !== null && tree.buckets_by_date[d]) || [];

/** The subject and bucket to open ``tree`` on at date ``d``: ``kept.subject`` when that date
 *  labels it, else the date's first subject, null when the date labels none; and ``kept.bucket``
 *  when that date lists it, else none, so no review source is drawn that the person did not
 *  choose. */
export function choiceForDate(
  tree: TreeContents,
  d: string | null,
  kept: { subject: string | null; bucket: string | null },
): { subject: string | null; bucket: string | null } {
  const subjects = subjectsForDate(tree, d);
  return {
    subject: subjects.find((s) => s === kept.subject) ?? subjects[0] ?? null,
    bucket: bucketsForDate(tree, d).find((b) => b === kept.bucket) ?? null,
  };
}

/** The most-recent date that actually has a labeled subject, or null if none do. */
function newestLabeledDate(tree: TreeContents): string | null {
  return defaultDate(tree.captures.filter((c) => subjectsForDate(tree, c.name).length > 0));
}

/** Start opening the listed project ``p`` on sensible defaults, preferring the newest date that
 *  actually has labels. */
export function openWithDefaults(p: ReadProject): Promise<void> {
  // Prefers a labeled date: an agent ingesting a still-unlabeled newer date would
  // otherwise land the human on a blank canvas with no date selector to recover.
  const { tree } = p;
  const date = newestLabeledDate(tree) ?? defaultDate(tree.captures);
  const { subject, bucket } = choiceForDate(tree, date, { subject: null, bucket: null });
  return startOpen(p, date, subject, bucket);
}
