# coachmodel: a what-if forecast for one cue, tested on simulated players

Report only. Nothing in Ghost imports this package. Every number below comes from simulated players, so every one
is **MOCK**, and every constant of the simulator and of the decision rule was set by hand before any result
existed (**ASSUMED**). The pass bars and kill rules were frozen in the build spec before the first run.

The simulator and the method were designed by the same hands. Passing a bar here shows that the pipeline works
on a world built to have the structure the method expects. It does not show that real players behave this way.

## 1. What it is

A forecast model that answers one question for one player: "if I give this cue at this size, what happens to
this player's own score, in units of their own shot-to-shot spread, and how sure am I?". It is a network that
predicts the body change and the launch change, then plain code that replays the player's own shots through the
ball physics to turn the launch change into a score change, then plain code that decides which cue to try, when
to test it with a short block of shots, and when to keep it.

Where it would sit in Ghost's loop: after measurement (the hit table gives the player's baseline shots) and
before the Claude agent picks a fix. The agent would call it as a tool, quote its what-if card, and log its
prediction; the next block of swings tests it. Today the agent's choice comes from fixed rules (`fixpolicy`).
This package asks whether a learned forecast does better than those rules and than simple statistical
baselines. "Boosted trees match the network, so no custom network is needed" is an acceptable answer.

## 2. How it works

### The simulated world ("ChainSim", `sim.py`, `packs.py`, `tails.py`)

Every sport skill is a "pack": 8 movement slots (4 "shared-rule" slots where every good player sits near the
optimum, 4 "style" slots that are personal), an efficiency curvature `Q`, an aim map `A` (slots to launch
angles), a side-effect pattern `S` (cueing one slot moves others), an incoming ball, and a toy physics tail
("wall" like squash, or "box" like a tennis serve). Three named packs (`wall_drive`, `net_serve`,
`target_pitch`) and any number of random ones come from one generator.

A player has an own optimum `x*`, a habit `h` that is compensated (the player still hits the target, so other
slots absorb a fault), execution noise with a synergy that cancels at the target, compliance `lam`, a range of
motion `R`, personal side effects `S_p`, and a re-aim strength `rho`. One shot:

    w = h + shift + chi c m_p + eps                                    movement (8 slots, in nu)
    v = V_p exp(-0.5 (w - x*)^T Q (w - x*)) (1 + chi c n_v) (1 + noise) speed
    (a, b) = tau_p + o_p + A_p w + chi c (n_a, n_b) + noise            elevation and direction
    score, miss, in = tail(v, a, b)                                    toy ball physics, no drag, no spin

A cue on slot `j` with sign `s` and dose `d` (in the player's own SD of that slot) asks for `T = s d sd_j`. The
player achieves `g = R tanh(lam T / R)`, which drags side effects `raw = g (e_j + S_p[:, j])`, and then the
other slots re-aim to keep hitting the target: `re = -rho Qm^-1 Am^T pinv(Am Qm^-1 Am^T) A_p raw`. During an
instructed block the spread also grows and the synergy weakens. That is the chain
**instruction -> body -> launch -> physics -> outcome**.

The truth for each of 64 candidate cues (8 slots x 2 signs x doses 0.5, 1, 2, 3) is a Monte Carlo pass with the
same random draws with and without the cue: `G = (mean score with cue - mean score without) / baseline score SD`.

Two test variants: a **null** world (cues do nothing) and a **warp** world (the mechanisms differ from the
training prior: dead zones and asymmetry in efficiency, bilinear aim terms, heavy-tailed noise, a different
saturation, dose-dependent side effects, weaker re-aim).

### What a method may see (`features.py`)

Only what Ghost could measure: 60 baseline shots (noisy slots, speed, angles, score, miss), level, three body
covariates, a noisy range-of-motion reading, the pack's public prior, and up to 3 own test blocks (30 cued
shots plus 30 fresh control shots each). A check in `validate` scans the feature code for any hidden parameter.

### The methods (`baselines.py`, `net.py`)

- B0: "no change" (mean 0). B2: population means per (level, shared or style, towards or away, dose).
- B3: the player's own score slope for the slot times the expected achieved shift. B4: the player's own test
  block, scaled to the dose.
- B5: pooled ridge regression on one tabular row per (player, cue). B6: gradient-boosted trees, with a second
  tree model for the variance.
- NET, the coach model: a small transformer. Tokens are the player, the 8 slots and the test blocks; each cue is
  a query that reads them. It predicts the 6 launch shifts and the 8 body shifts, each as a Gaussian. Plain code
  then replays the player's own 60 shots through the pack's tail with the predicted launch shifts (tail mean),
  propagates the predicted spreads by finite differences (tail sd), and a small calibrator network maps these to
  the final mean and sd of `G`.
- NETD: the same network with one direct head for `G` and no tail (an ablation).
- ORACLE: the true `G` (an upper bound for the loop).
- Two regimes: "specialist" (trained on 6000 simulated players of that sport) and "generalist" (trained on
  1500 random packs x 16 players, never on the three named packs).

### The what-if card (`card.py`)

For one player and one cue: the instruction in words, the predicted body change on all 8 slots, the predicted
launch change, the predicted score change with an 80% interval, P(better) = P(G > 0), P(worse) = P(G < -0.10),
the envelope margin, the guards it passed and the decision. Every card says `"label": "MOCK"`.

### The decision rule and the try/keep loop (`decide.py`, `protocol.py`)

Plain code, with constants per level (rec, club, elite). Hard limits come first: the pack's forbidden cue is
never offered; the dose must fit the level's budget (rec 3 own-SD on a shared slot, elite 1); the change must
fit the player's range of motion; on a shared slot the cue must point back towards the expected optimum.

A cue may be **tried** when P(G > 0) >= 0.55, P(G < -0.10) <= twice the level's harm cap, and E[G] is at least
half the level's minimum gain. It is **kept** only when, after its own test block, it passes the full bar
(P(G > 0) >= 0.80 / 0.85 / 0.90, harm probability under the cap 0.10 / 0.07 / 0.05, E[G] >= the minimum gain)
AND the player's own measured score change has z >= 1. Among the cues that may be tried it picks the highest
`E[G] - lambda x dose` (lambda grows with level, so elite players get smaller changes). Tests per player: rec 2,
club 3, elite 6. The result is one kept change or "no change".

Compared against: M0 (Ghost's current logic in miniature: test the textbook fix, keep on a one-sided z >= 1.645),
B1 (keep the textbook fix with no test) and B1N (fix whatever slot is furthest from the norm, style included).

### Commands (from `services/`)

    python -m coachmodel simulate --pack wall_drive --players 3
    python -m coachmodel bakeoff --quick
    python -m coachmodel bakeoff --full
    python -m coachmodel card --pack wall_drive --player-seed 7
    python -m coachmodel tabpfn-check
    python -m coachmodel.validate --synthetic --results <results.json>

`--full` writes `data/processed/frontier/coachmodel/bakeoff-full-seed<seed>-<n>/` (git-ignored): `results.json`
and the trained network weights, which `card` loads.

## 3. The checks

SECTION3

## 4. The pre-registered test on court data (report only, not run)

No command exists yet, and `validate` has no `--real` mode. The test needs instructed blocks that have not been
recorded: for one player, a baseline of at least 60 forehand drives, then blocks of 30 drives with one cue and
30 without, for several cues and doses.

- Hypothesis: for cues the model has not seen tested for this player, its forecast of the player's own score
  change is calibrated and sharper than the population baseline.
- Metric: for each recorded block, the measured score change in own-SD with its standard error, against the
  forecast widened by that standard error. Coverage of the 80% interval, and CRPS against B2 and B5 on the same
  blocks.
- Pass bar (fixed now): over at least 40 blocks from at least 4 players, coverage in [0.70, 0.90] and CRPS at
  most 0.90 x B2's. A sham block (the "cue" is "play as normal") is kept by the loop at most 10% of the time.
- What would falsify it: coverage below 0.70 (the model is over-confident on real bodies), or CRPS no better
  than B2 (the network adds nothing over population averages), or sham blocks kept more than 10% of the time.

## 5. Limits and assumptions, most serious first

1. **Same designer for the world and the method.** ChainSim has exactly the chain the network is built to read
   (cue, body, launch, physics, score), with Gaussian-ish noise and smooth saturation. A real body may not
   factor this way. Every pass here is evidence that the code works, not that the idea works on people.
2. **Same-session effect only.** The simulator has no learning curve. A change that is worse today and better
   after a week of practice looks harmful here, so the loop is biased towards "no change" and small changes.
3. **The 8 slots are made up.** Their names carry no physics; each pack's matrices give them a role. Ghost does
   not measure these 8 numbers per shot today. Mapping the hit table's real columns onto slots is not built.
4. **Toy physics.** The tails have no drag and no spin. One departure from the spec: the ball's height at the
   wall (or over the net) is clamped at the floor (0 m). Without it, a near-zero speed sent the height to minus
   infinity and gave a few players a score SD of 10^8 in the warp world and 141 pts in the nominal world, which
   made their `G` meaningless. With it, the largest |G| is 4.7 (nominal) and 3.2 (warp).
5. **The generalist's "new sports" come from the same generator.** The three named packs are the random
   generator run from fixed seeds with a few settings overwritten, so zero-shot transfer here is transfer
   inside one family of made-up sports, not to a sport the designer did not imagine.
6. **One warp.** The warp world is one specific set of mismatches chosen in advance. Other mismatches could
   break the model in other ways.
7. **Test blocks are long.** One block is 30 cued and 30 control shots; an elite player may use 6 blocks (360
   shots). That is a full session or more on court.
8. **Few network trials.** The network's settings were chosen on the validation split with a handful of
   development runs (section 3 lists what changed). A wider search might help NET or the trees.
9. **Not built:** a `--real` mode, any link into Ghost's agent or app, a learning curve, real slot measurement,
   and the TabPFN baseline (its weights' host is blocked here, so `tabpfn-check` prints NOT RUN).
