/**
 * What the game remembers, in this browser only: your best rounds, which days you played, and your settings. Everything
 * works without it (a private window, blocked storage), it just forgets.
 */
import { isPace, type Take } from "./take";
import type { PaceId } from "./rally";

const KEY = "ghost-rally:1";
interface Saved { days: string[]; rounds: number; pace: PaceId; name: string; learned: boolean; sound: boolean; best: Record<string, Take>; top: number }
const FRESH: Saved = { days: [], rounds: 0, pace: "gentle", name: "", learned: false, sound: true, best: {}, top: 0 };

export function dayNumber(d = new Date()) { return Math.floor(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 86_400_000); }
export const dateOf = (day: number) => new Date(day * 86_400_000);
export const shortDate = (day: number) => dateOf(day).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
export const longDate = (day: number) => dateOf(day).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", timeZone: "UTC" });
const iso = (day: number) => dateOf(day).toISOString().slice(0, 10);
const dayOf = (s: string) => Math.floor(Date.parse(`${s}T00:00:00Z`) / 86_400_000);

export class Store {
  data: Saved;
  constructor(private box: Pick<Storage, "getItem" | "setItem"> | null) {
    let read: Partial<Saved> = {};
    try { read = JSON.parse(box?.getItem(KEY) ?? "{}") ?? {}; } catch { /* start fresh */ }
    this.data = {
      ...FRESH, ...read,
      days: Array.isArray(read.days) ? read.days.filter((d) => /^\d{4}-\d\d-\d\d$/.test(d)) : [],
      pace: isPace(read.pace) ? read.pace : "gentle",
      best: read.best && typeof read.best === "object" ? read.best : {},
    };
  }
  save() {
    try { this.box?.setItem(KEY, JSON.stringify(this.data)); }
    catch { // Full: the body recordings are the only big thing here, so let those go first.
      for (const t of Object.values(this.data.best)) delete t.motion;
      try { this.box?.setItem(KEY, JSON.stringify(this.data)); } catch { /* play on without saving */ }
    }
  }
  /** Your own best on this wall and pace, or else your best from the last day you played this pace. */
  mine(day: number, pace: PaceId): Take | null {
    const own = Object.values(this.data.best).filter((t) => t.pace === pace && t.day <= day && Array.isArray(t.shots));
    return own.sort((a, b) => b.day - a.day)[0] ?? null;
  }
  /** Record a finished round. True when it is your best on that wall. */
  finish(take: Take, today = dayNumber()): boolean {
    const d = this.data, key = `${take.day}:${take.pace}`, was = d.best[key], better = !was || take.score > was.score;
    if (!d.days.includes(iso(today))) d.days.push(iso(today));
    d.rounds++; d.top = Math.max(d.top, take.score);
    if (better && take.score > 0) d.best[key] = take;
    // Bodies are kept for the newest four walls, scores for the newest forty.
    Object.entries(d.best).sort((a, b) => b[1].day - a[1].day).forEach(([k, t], i) => { if (i >= 40) delete d.best[k]; else if (i >= 4) delete t.motion; });
    this.save();
    return better && take.score > 0;
  }
  /** Plain words for "did they come back?", to send to whoever is testing the game. */
  report(): string | null {
    const days = [...this.data.days].sort(); if (!days.length) return null;
    const later = days.length - 1, first = dayOf(days[0]), week = days.filter((d) => dayOf(d) - first >= 7).length;
    return [
      `Ghost Rally: first played ${shortDate(first)}.`,
      later ? `Came back on ${later} other day${later === 1 ? "" : "s"}: ${days.slice(1).map((d) => shortDate(dayOf(d))).join(", ")}.` : "Not played on another day yet.",
      `A week or more after the first go: ${week ? `yes, ${week} day${week === 1 ? "" : "s"}` : "not yet"}.`,
      `${this.data.rounds} round${this.data.rounds === 1 ? "" : "s"}, best ${this.data.top.toLocaleString("en-GB")}.`,
    ].join(" ");
  }
}
