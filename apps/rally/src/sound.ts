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
  /** A step up a five-note scale for each ball in a row, so a run sounds like one. */
  private note(step: number) { const scale = [0, 2, 4, 7, 9]; const s = Math.min(step, 19); return 330 * 2 ** ((scale[s % 5] + 12 * Math.floor(s / 5)) / 12); }

  bounce() { this.tone(150, 70, 0.09, 0.28); this.noise(500, 0.04, 0.1); }
  hit(streak: number, power: boolean) { this.noise(2400, 0.05, 0.5, 0, 0.8); this.tone(this.note(streak), this.note(streak) * 0.98, 0.16, 0.24, 0, "triangle"); if (power) this.tone(this.note(streak) * 1.5, this.note(streak) * 1.5, 0.3, 0.16, 0.03, "triangle"); }
  wall(tiles: number, streak: number, bonus: boolean) {
    this.tone(210, 90, 0.1, 0.5); this.noise(900, 0.06, 0.35);
    for (let i = 0; i < Math.min(4, tiles); i++) { const f = this.note(streak) * (2 + i * 0.5); this.tone(f, f * 0.99, 0.26, 0.09, 0.015 * i); this.tone(f * 2.76, f * 2.7, 0.12, 0.05, 0.015 * i); }
    if (bonus) [0, 0.07, 0.14].forEach((w, i) => this.tone(this.note(10 + i * 2), this.note(10 + i * 2), 0.22, 0.13, w, "triangle"));
  }
  miss() { this.tone(170, 80, 0.26, 0.16, 0, "triangle"); }
  clear() { [0, 2, 4, 5, 7].forEach((n, i) => this.tone(this.note(n + 5), this.note(n + 5), 0.4, 0.17, i * 0.075, "triangle")); }
  tick(last = false) { this.tone(last ? 880 : 440, last ? 880 : 440, last ? 0.35 : 0.12, 0.22, 0, "triangle"); }
  end(won: boolean) { (won ? [5, 7, 9, 10, 12] : [7, 5, 4]).forEach((n, i) => this.tone(this.note(n), this.note(n), 0.5, 0.17, i * 0.12, "triangle")); }
}
