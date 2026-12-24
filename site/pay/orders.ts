// What this browser remembers about orders, and how a page asks the server about one. A key is all that is kept: what
// was bought, and whether it's paid, is always asked for again.

import { pass } from "../../app/keep/pass";

const ORDERS_KEY = "regroove.orders.v1";
const PAID_KEY = "regroove.paid.v1";
const KEY = /^cs_(test|live)_[A-Za-z0-9]{10,200}$/;

export type Order = {
  key: string;
  number: string;
  offer: { id: string; name: string; for: "player" | "coach"; every: "month" | "year" | null; link: boolean; next: string; money: string; terms: string };
  test: boolean;
  state: "unfinished" | "paid" | "refunded" | "stuck" | "active" | "ending" | "unpaid" | "ended";
  pence?: number;
  back?: number;
  backAt?: number | null;
  at?: number;
  until?: number;
  open?: boolean;
  receipt?: string | null;
  /** What a year costs, when this monthly payment could be moved to one. */
  yearly?: number;
  /** A year that is agreed but not paid yet, and Stripe's page to pay it on. */
  waiting?: { pence: number; url: string };
  /** Stop before this and all of the last payment comes back. */
  allBack?: { pence: number; until: number };
};
export const isRunning = (o: Order) => ["active", "ending", "unpaid"].includes(o.state);
export type Why = "closed" | "changed" | "already" | "none" | "late" | "bank" | "byhand" | "declined" | "unfinished" | "signin" | "taken" | "post" | "elsewhere" | "busy" | "down";
export type Answer<T> = ({ ok: true } & T) | { ok: false; why: Why };

export const isKey = (key: unknown): key is string => typeof key === "string" && KEY.test(key);

/** The keys saved here, newest first. */
export function savedKeys(text: string | null): string[] {
  try {
    const all: unknown = JSON.parse(text ?? "[]");
    return Array.isArray(all) ? [...new Set(all.filter(isKey))].slice(0, 20) : [];
  } catch {
    return [];
  }
}
export const withKey = (keys: string[], key: string) => [key, ...keys.filter((k) => k !== key)];

export function readKeys(): string[] {
  try {
    return savedKeys(window.localStorage.getItem(ORDERS_KEY));
  } catch {
    return [];
  }
}
/** False when this browser keeps nothing. The order is still in Stripe, and its number and email find it. */
export function saveKeys(keys: string[]): boolean {
  try {
    if (keys.length) window.localStorage.setItem(ORDERS_KEY, JSON.stringify(keys));
    else window.localStorage.removeItem(ORDERS_KEY);
    return true;
  } catch {
    return false;
  }
}

/** Which coach is signed in here, on a site where a coach can sign in. Only these questions are told: none of the others needs it. */
export const coach = (): Promise<string | null> => (process.env.COACH_KEEP === "on" ? pass() : Promise.resolve(null));
const TELL = ["start", "plan", "link"];

/** Until when this browser's coach has paid, as Stripe last said, so the coach page needn't ask each time it's opened. */
export function readPaid(): number {
  try {
    return Number(window.localStorage.getItem(PAID_KEY)) || 0;
  } catch {
    return 0;
  }
}
export function savePaid(until: number) {
  try {
    window.localStorage.setItem(PAID_KEY, String(until));
  } catch {}
}
export function forgetPaid() {
  try {
    window.localStorage.removeItem(PAID_KEY);
  } catch {}
}

/** Asks the server, and always gets an answer: silence for 45 seconds is "down". */
export async function ask<T>(what: string, body?: object): Promise<Answer<T>> {
  const stop = new AbortController();
  const late = window.setTimeout(() => stop.abort(), 45_000);
  try {
    const me = TELL.includes(what) ? await coach() : null;
    const headers = { ...(body ? { "content-type": "application/json" } : {}), ...(me ? { authorization: me } : {}) };
    const got = await fetch(`/api/pay/${what}`, { signal: stop.signal, headers, ...(body ? { method: "POST", body: JSON.stringify(body) } : {}) });
    const answer = (await got.json()) as Answer<T>;
    return typeof answer?.ok === "boolean" ? answer : { ok: false, why: "down" };
  } catch {
    return { ok: false, why: "down" };
  } finally {
    window.clearTimeout(late);
  }
}

/** Only ever leaves for Stripe's own page. */
export function goToStripe(url: string): boolean {
  if (!/^https:\/\/checkout\.stripe\.com\//.test(url)) return false;
  window.location.assign(url);
  return true;
}
