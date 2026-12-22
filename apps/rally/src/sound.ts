/** Every sound is made here from tones and noise, so there is nothing to download and nothing to license. */
export class Sound {
  private ctx: AudioContext | null = null;
  private out: GainNode | null = null;
  private hiss: AudioBuffer | null = null;
  on = true;

  /** Browsers only allow sound after a tap, so call this from one. */
  wake() {
    if (!this.ctx) {
      const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext; if (!Ctx) return;
      try { this.ctx = new Ctx(); } catch { return; }
      const squash = this.ctx.createDynamicsCompressor(); this.out = this.ctx.createGain(); this.out.gain.value = 0.7; this.out.connect(squash).connect(this.ctx.destination);
      this.hiss = this.ctx.createBuffer(1, this.ctx.sampleRate / 2, this.ctx.sampleRate); const d = this.hiss.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    }
    void this.ctx.resume?.();
  }
  private tone(freq: number, to: number, long: number, loud: number, wait = 0, type: OscillatorType = "sine") {
    if (!this.ctx || !this.out || !this.on) return; const t = this.ctx.currentTime + wait, o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = type; o.frequency.setValueAtTime(freq, t); o.frequency.exponentialRampToValueAtTime(Math.max(20, to), t + long);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(loud, t + 0.004); g.gain.exponentialRampToValueAtTime(0.0001, t + long); o.connect(g).connect(this.out); o.start(t); o.stop(t + long + 0.02);
  }
  private noise(freq: number, long: number, loud: number, wait = 0, q = 1) {
    if (!this.ctx || !this.out || !this.hiss || !this.on) return; const t = this.ctx.currentTime + wait, s = this.ctx.createBufferSource(), f = this.ctx.createBiquadFilter(), g = this.ctx.createGain();
    s.buffer = this.hiss; f.type = "bandpass"; f.frequency.value = freq; f.Q.value = q; g.gain.setValueAtTime(loud, t); g.gain.exponentialRampToValueAtTime(0.0001, t + long); s.connect(f).connect(g).connect(this.out); s.start(t, Math.random() * 0.2, long + 0.02);
  }
  /** The three notes of a chord, one for each part of the swing: you can hear a clean one with your eyes on the ball. */
  private note(step: number) { return 262 * 2 ** (([0, 4, 7, 12, 16, 19][Math.min(5, step)] + this.key) / 12); }
  /** How far the chord has climbed. It goes up as a rally gets longer, so everyone in the room can hear it building. */
  private key = 0;
  climb(shots: number) { this.key = [0, 0, 2, 2, 4, 4, 5, 5, 7, 7, 9, 9, 11, 11, 12][Math.min(14, shots)]; }

  up() { this.tone(this.note(0), this.note(0), 0.3, 0.13, 0, "triangle"); }
  hit(front: boolean, up: boolean) { this.noise(front ? 2400 : 1100, 0.05, front ? 0.55 : 0.3, 0, 0.8); this.tone(front ? 240 : 150, front ? 120 : 80, 0.09, 0.4); if (front) this.tone(this.note(1), this.note(1), 0.34, up ? 0.17 : 0.1, 0.01, "triangle"); }
  through(clean: boolean, run: number) { this.tone(this.note(2), this.note(2), 0.4, 0.15, 0, "triangle"); if (clean) { this.tone(this.note(3), this.note(3), 0.5, 0.13, 0.08, "triangle"); if (run > 1) this.tone(this.note(4), this.note(4), 0.5, 0.1, 0.16, "triangle"); } }
  theirs(quick: boolean) { this.noise(1700, 0.045, quick ? 0.34 : 0.2, 0, 0.8); this.tone(200, 110, 0.07, 0.22); }
  wall(big: boolean) { this.tone(210, 90, 0.1, big ? 0.5 : 0.24); this.noise(900, 0.06, big ? 0.32 : 0.14); }
  bounce(soft = false) { this.tone(150, 70, 0.09, soft ? 0.12 : 0.26); this.noise(500, 0.04, soft ? 0.05 : 0.1); }
  /** A ball that is asking to be put away. */
  chance() { [3, 4, 5].forEach((n, i) => this.tone(this.note(n), this.note(n), 0.16, 0.1, i * 0.07, "triangle")); }
  /** It has been put away: the hardest sound in the game. */
  smash() { this.noise(3200, 0.09, 0.8, 0, 0.6); this.tone(190, 48, 0.32, 0.7); this.noise(700, 0.28, 0.28, 0.02); }
  miss() { this.tone(170, 80, 0.26, 0.16, 0, "triangle"); }
  point(won: boolean) { (won ? [2, 3, 5] : [1, 0]).forEach((n, i) => this.tone(this.note(n), this.note(n), 0.36, 0.15, i * 0.09, "triangle")); }
  tick(last = false) { this.tone(last ? 880 : 440, last ? 880 : 440, last ? 0.35 : 0.12, 0.22, 0, "triangle"); }
  end(won: boolean) { (won ? [0, 1, 2, 3, 5] : [3, 2, 0]).forEach((n, i) => this.tone(this.note(n), this.note(n), 0.5, 0.17, i * 0.12, "triangle")); }
}
