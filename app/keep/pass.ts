// Which signed-in coach this browser is, for a small page of our own that has no React and doesn't save anything, such as
// a receipt. The coach page itself asks its engine (`bearer`).

import { tokenOf } from "./lock";
import { openRow, readRow } from "./row";

/** The `Authorization` header that says which coach this is, or null when nobody is signed in, or anything goes wrong.
 *  Only ever sent to our own address: whoever has it can save over the coach's box, though not read it. */
export async function pass(): Promise<string | null> {
  if (process.env.COACH_KEEP !== "on") return null;
  try {
    const db = await openRow(false);
    if (!db) return null;
    const saved = await readRow(db).finally(() => db.close());
    return saved && !saved.making ? `Bearer ${await tokenOf(saved.master)}` : null;
  } catch {
    return null;
  }
}
