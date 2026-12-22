// What the player hears. A short sound always comes first, made here from tones, so the message gets through in a loud
// hall or on a phone with no voice: two notes up = there, one low note = the cue. Then a few words, in one of the
// phone's own voices. A voice that lives on a server is never used, because it would send the coach's words away.

type Tone = "tick" | "there" | "cue" | "plain";
type SessionNavigator = Navigator & { audioSession?: { type: string } };

export class Voice {
  private ctx: AudioContext | null = null;
  private words: SpeechSynthesisVoice | null = null;

  /** Browsers allow sound only after a tap, so call this from one. */
  wake() {
    // An iPhone's side switch silences a web page unless it says it is playing something meant to be heard.
    try {
      const session = (navigator as SessionNavigator).audioSession;
      if (session) session.type = "playback";
    } catch {
      // Not offered here: the ringer switch has to be on.
    }
    try {
      this.ctx ??= new AudioContext();
      void this.ctx.resume();
    } catch {
      this.ctx = null;
    }
    this.pick();
    if ("speechSynthesis" in window) {
      window.speechSynthesis.onvoiceschanged = () => this.pick();
      // An iPhone lets a page speak on its own only after it has spoken once from a tap, so say nothing, silently.
      const u = new SpeechSynthesisUtterance(" ");
      u.volume = 0;
      if (this.words) {
        u.voice = this.words;
        window.speechSynthesis.speak(u);
      }
    }
  }

  /** True when this phone has a voice of its own to speak with. */
  get speaks() {
    return this.words !== null;
  }

  private pick() {
    if (!("speechSynthesis" in window)) return;
    const own = window.speechSynthesis.getVoices().filter((v) => v.localService && v.lang.toLowerCase().startsWith("en"));
    this.words = own.find((v) => /en[-_]gb/i.test(v.lang)) ?? own[0] ?? null;
  }

  say(tone: Tone, words = "") {
    const notes: Record<Tone, [hz: number, at: number, long: number, loud: number][]> = {
      tick: [[1250, 0, 0.05, 0.12]],
      there: [[523, 0, 0.16, 0.5], [784, 0.15, 0.32, 0.5]],
      cue: [[262, 0, 0.36, 0.5]],
      plain: [[440, 0, 0.16, 0.35]],
    };
    let end = 0;
    if (this.ctx) {
      void this.ctx.resume();
      for (const [hz, at, long, loud] of notes[tone]) {
        const t = this.ctx.currentTime + at, o = this.ctx.createOscillator(), g = this.ctx.createGain();
        o.type = "triangle";
        o.frequency.value = hz;
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(loud, t + 0.008);
        g.gain.exponentialRampToValueAtTime(0.0001, t + long);
        o.connect(g).connect(this.ctx.destination);
        o.start(t);
        o.stop(t + long + 0.02);
        end = Math.max(end, at + long);
      }
    }
    if (!words || !this.words) return;
    const u = new SpeechSynthesisUtterance(words);
    u.voice = this.words;
    u.lang = this.words.lang;
    window.speechSynthesis.cancel();
    window.setTimeout(() => window.speechSynthesis.speak(u), end * 1000);
  }

  stop() {
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    void this.ctx?.close();
    this.ctx = null;
  }
}
