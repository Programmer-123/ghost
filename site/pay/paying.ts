// Asking a coach to pay, once they have more players than the free ones. The players page uses this (app/coach/pay-note.tsx).
// Nothing here can lock, hide or remove anything: the worst it does is show a sentence.

import { ask, coach, forgetPaid, isRunning, readKeys, readPaid, savePaid, type Order } from "./orders";

/** What the site is built with, or null when nothing is for sale: how many players are free, and the prices in words. */
export type Asking = { free: number; prices: string[] };
export function askingFrom(text: string | undefined): Asking | null {
  return text ? (JSON.parse(text) as Asking) : null;
}

type None = { state: "none" }; // what "plan" answers when there's no payment on the account
const SLACK = 3 * 86_400_000; // a payment can take a day or two to go through

/** Does whoever uses this browser pay, by an order kept here or on the account they're signed in to? null when that can't
 *  be found out, and then nobody should be asked for money. */
export async function isPaying(now = Date.now()): Promise<boolean | null> {
  if (readPaid() > now) return true;
  const looks = readKeys().map((key) => ask<Order | None>("look", { key }));
  const got = await Promise.all((await coach()) ? [...looks, ask<Order | None>("plan")] : looks);
  const mine = got.flatMap((o) => (o.ok && o.state !== "none" && o.offer.every && isRunning(o) ? [o] : []));
  const until = Math.max(0, ...mine.filter((o) => o.state !== "unpaid").map((o) => o.until ?? 0));
  if (until) savePaid(until + SLACK);
  else forgetPaid();
  if (mine.length) return true;
  return got.some((o) => !o.ok && o.why !== "none" && o.why !== "signin") ? null : false;
}

const NOT_NOW = "regroove.notnow.v1";
/** They said "Not now" with this many players, so they aren't asked again until there is one more. */
export function notNow(players: number) {
  try {
    window.localStorage.setItem(NOT_NOW, String(players));
  } catch {}
}
export function saidNotNow(): number {
  try {
    return Number(window.localStorage.getItem(NOT_NOW)) || 0;
  } catch {
    return 0;
  }
}

/** Should they be asked? `players` is their own, without a team's or the made-up ones. */
export const shouldAsk = async (asking: Asking | null, players: number) => !!asking && players > asking.free && players > saidNotNow() && (await isPaying()) === false;
