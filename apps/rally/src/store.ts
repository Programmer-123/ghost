/**
 * What the game remembers, in this browser only: which days you played, who you have beaten, your best in the week's
 * twelve, and how late your camera is. Everything works without it (a private window, blocked storage), it just forgets.
 */
import { levelOf, type LevelId } from "./match";

const KEY = "ghost-rally:1";
interface Saved { days: string[]; games: number; level: LevelId; beaten: string[]; weeks: Record<string, number>; offset: number; sound: boolean; night: Night }
/** Two-player games on one day, and how many were followed by another go from the same two people. */
export interface Night { day: number; games: number; again: number }

export function dayNumber(d = new Date()) { return Math.floor(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 86_400_000); }
export const shortDate = (day: number) => new Date(day * 86_400_000).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const iso = (day: number) => new Date(day * 86_400_000).toISOString().slice(0, 10);
const dayOf = (s: string) => Math.floor(Date.parse(`${s}T00:00:00Z`) / 86_400_000);

export class Store {
  data: Saved;
  constructor(private box: Pick<Storage, "getItem" | "setItem"> | null) {
    let read: Partial<Saved> = {};
    try { read = JSON.parse(box?.getItem(KEY) ?? "{}") ?? {}; } catch { /* start fresh */ }
    const list = (v: unknown, ok: RegExp) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && ok.test(x)) : []), num = (v: unknown, or: number) => (typeof v === "number" && Number.isFinite(v) ? v : or);
    this.data = {
      days: list(read.days, /^\d{4}-\d\d-\d\d$/), games: num(read.games, 0), level: levelOf(read.level).id, beaten: list(read.beaten, /^[a-z]+$/), offset: Math.max(-40, Math.min(320, num(read.offset, 40))), sound: read.sound !== false, night: read.night && [read.night.day, read.night.games, read.night.again].every((n) => typeof n === "number") ? read.night : { day: 0, games: 0, again: 0 },
      weeks: Object.fromEntries(Object.entries(read.weeks && typeof read.weeks === "object" ? read.weeks : {}).filter(([k, v]) => /^\d+$/.test(k) && typeof v === "number").slice(-60)),
    };
  }
  save() { try { this.box?.setItem(KEY, JSON.stringify(this.data)); } catch { /* play on without saving */ } }
  /** A game was finished today. */
  played(today = dayNumber()) { const d = this.data; if (!d.days.includes(iso(today))) d.days.push(iso(today)); d.games++; this.save(); }
  /** Two people finished a game, or the same two started another. */
  pair(what: "games" | "again", today = dayNumber()) { if (this.data.night.day !== today) this.data.night = { day: today, games: 0, again: 0 }; this.data.night[what]++; this.save(); }
  tonight(today = dayNumber()): string | null {
    const { day, games: n, again } = this.data.night; if (day !== today || !n) return null;
    return `Today: ${n} two-player game${n === 1 ? "" : "s"}. ${again ? `${again} time${again === 1 ? "" : "s"} the same two went again.` : "Nobody has gone again yet."}`;
  }
  beat(id: LevelId) { if (!this.data.beaten.includes(id)) this.data.beaten.push(id); this.save(); }
  best(week: number): number | null { return this.data.weeks[week] ?? null; }
  /** True when it is your best this week. */
  week(week: number, points: number) { const was = this.best(week); if (was !== null && points <= was) return false; this.data.weeks[week] = points; this.save(); return true; }
  /** Plain words for "did they come back?", to send to whoever is testing the game. */
  report(): string | null {
    const days = [...this.data.days].sort(), n = this.data.games; if (!days.length) return null;
    const later = days.length - 1, first = dayOf(days[0]), week = days.filter((d) => dayOf(d) - first >= 7).length;
    return [
      `Ghost Rally: first played ${shortDate(first)}.`,
      later ? `Came back on ${later} other day${later === 1 ? "" : "s"}: ${days.slice(1).map((d) => shortDate(dayOf(d))).join(", ")}.` : "Not played on another day yet.",
      `A week or more after the first go: ${week ? `yes, ${week} day${week === 1 ? "" : "s"}` : "not yet"}.`,
      `${n} game${n === 1 ? "" : "s"}.`,
    ].join(" ");
  }
}
