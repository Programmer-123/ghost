# soundprint: where on the strings the ball met the racket, from the racket's sound

Report only. Nothing in Ghost's coach, trial runner, measuring code, acoustic code or trial model imports this
package, and every output carries `"report_only": true`. Every number below was printed by
`python -m soundprint.validate`. Every one is MOCK (simulated) or ASSUMED (a planted size), except the two real
recordings' numbers quoted from `acoustic/slowed.py` in row R0, which are MEASURED. No session has contact labels
yet, so nothing here is checked on court data.

In short: `python -m soundprint.validate --synthetic` gives **6 PASS, 1 FAIL (S5) and 31 REPORT** on
seed set 0 (the pre-registered run) and the same on seed set 1, with no pass within 10% of its bar. S1 and S2 pass
well clear of their bars, but they are **favoured by construction**: the MOCK sound model plants the very features
the estimator reads. **S5 fails** on both seed sets (91.0% and 89.5% of null runs inside the band, against 95%);
section 3 shows the cause with printed rows. `--real` prints NOT RUN and exits 3: no session has contact labels.

## 1. What it is

A centred strike rings the strings cleanly, while a hit near the frame sounds duller and shorter, with more low
frame energy. soundprint reads the 42 ms of phone audio around each hit's racket sound and predicts how far from the
sweet spot the ball met the strings, plus a clean / off-centre call at 4 cm, from sound alone. It sits beside the
measuring step, reading a session's hit table and clips after `measure/build.py` has made them and changing
nothing in them.

## 2. How it works

**The window.** From 2 ms before the racket onset to 40 ms after it. The onset is never found again by soundprint:
on MOCK clips it is the racket event of the repo's own `acoustic.onsets` and `acoustic.events` (the Hit that pairs
a racket sound with its wall sound); on real clips it is the hit table's `t_contact_s`, which `measure.build` took
from that same racket event. Only hits whose racket sound was paired with a wall sound are used. The wall sound is
never used: asking for a window at an event labelled "wall" (or anything but "racket"), at a Hit's wall event, or
within 1 ms of a row's `t_wall_s` raises `WallSoundError` (check S6).

**The spectrum.** The window is tapered over its last 10% only and zero-padded to 4096 points (11.7 Hz bins at
48 kHz). Court noise is read from up to two 42 ms stretches just before the window (130 ms to 6 ms before the
onset; the quieter one when they differ by more than 6 dB) and subtracted:

    P(f) = max(P_window(f) - P_noise(f), 0.001 P_window(f))

**Distance.** Air absorbs high frequencies over the phone's d metres (ASSUMED 0.0016 (f / 1 kHz)^1.7 dB per metre,
close to ISO 9613-1 at 20 C, 50% humidity; 0.05 dB/m at 8 kHz). That loss is added back:
P(f) x 10^(alpha(f) d / 10). d comes from session.yaml's tape-measured phone and hitting-spot positions (STATED),
with the hit's own `contact_x_m` and `contact_z_m` when the hit table has them.

**Features** (all ratios, so a louder hit gives the same numbers; a unit test checks that ten times the sound changes
no feature): log spectral centroid; log 85% roll-off; log10 share of the 80 Hz to 8 kHz energy in
the frame band (100 to 480 Hz), the string band (480 to 1500 Hz) and the high band (1.5 to 8 kHz); log spectral
flatness (geometric over arithmetic mean); log10 ratio of the first two string modes (the strongest peak f1 in 450
to 900 Hz and 1.593 f1, a round membrane's (1,1) over (0,1) ratio, each summed over +-6%); the decay rate in dB per
ms of the frame band and of the string band from 2 to 38 ms after the onset (a line through 4 ms frame energies);
and onset sharpness, the log10 share of the first 20 ms's high-band energy that arrives in the first 2 ms.

**Loudness.** L = 10 log10(energy in 80 Hz to 8 kHz) + 20 log10(d / 5 m), the hit's level referred to 5 m. Inside
each training fold, each feature's line on L is fitted (F = b0 + b1 L) and removed, so what loudness (ball speed)
explains of a feature does not read as contact.

**Model** (`model.py`, numpy only). Ridge regression on the loudness-corrected features, each column scaled on the
training rows:

    w = (Z^T Z + alpha I)^-1 Z^T (y - mean y),    y_hat = mean y + z w

with alpha chosen from 17 values (1e-3 to 1e5) by leaving one training block out at a time. The baseline is
k-nearest neighbours (k from 5, 10, 20, 40, chosen the same way) on the same scaled features. A choice at the end
of its grid is counted and printed (rows E and S5e).

**Scoring.** One whole block is held out at a time (a block shares its phone spot, string tension and microphone),
and every learnt step (loudness lines, scaling, alpha or k) is fitted inside the training blocks only. A unit test
checks that changing a held-out block's labels changes none of that block's predictions. Held-out R^2 is pooled:
R^2 = 1 - sum (y - y_hat)^2 / sum (y - mean y)^2. AUC is the Mann-Whitney probability that an off-centre hit
(labelled over 4 cm) outranks a clean one, ties half. Its score is the held-out prediction less its fold's
intercept (the training blocks' mean label): that intercept is the same for every hit of the held-out block and
says nothing about any hit, but it is lower when the held-out block's own labels are higher, which skews pooled
predictions against the labels. The fixed-threshold classifier calls a hit off-centre when its prediction is over
4 cm (row S2a).

**The MOCK racket sound model** (`synth.py`, every size ASSUMED, printed in rows A1 to A10). A round string bed of
radius 11 cm with the sweet spot at its middle. Contact (u, v): u along the shaft, v across, u ~ N(0, 3.5 cm),
v ~ N(0, 2.5 cm), kept within 0.9 of the radius. The sound:

    string modes at 600 Hz x (1, 1.593, 2.136), amplitudes J0(2.405 rho), |J1(3.832 rho)|, 0.6 |J2(5.136 rho)|,
        rho = r / a, ringing 8 ms x (1 - 0.4 rho) (shorter near the rim)
    frame bending at 180 Hz, amplitude 0.6 (0.08 + |u| / a), 30 ms;  torsion at 400 Hz, 0.5 (0.05 + |v| / a), 20 ms
    a pop of the ball on the strings: noise high-passed at 1 kHz and low-passed at 6 kHz x (1 - 0.4 rho)

Mode frequencies are of the order of tennis values in Brody, Cross and Lindsey (2002), "The Physics and
Technology of Tennis" (a string bed near 500 to 650 Hz, a frame's first bending mode near 100 to 200 Hz), put a
little higher for a squash racket's smaller head. None is a squash measurement. Ball speed (20 to 60 m/s) sets
loudness (modes x (v / 30), pop x (v / 30)^1.5) and the contact time 3.5 ms x (v / 30)^-0.2, which weights each
mode by 1 / sqrt(1 + (f T)^2): faster hits are louder and a little brighter. The phone hears the sound straight
(1 / d, less air absorption), off the floor (gain 0.8) and as reverberation (decaying noise whose total energy over
the straight sound's is (d / r_c)^2, r_c = 0.057 sqrt(V / RT60), V = 300 m^3, RT60 1.5, 1.2, 0.8 s below 1 kHz,
1 to 4 kHz and above 4 kHz). Each block has its own microphone tilt (sd 0.5 dB per octave), string tension (sd 2%
on the string modes) and phone distance (5 m, sd 0.3 m, stated with a 0.1 m tape error); each hit jitters every
mode's amplitude (25%) and frequency (2%). Pink court noise is fixed in absolute level, 30 dB below a centred
30 m/s hit at 5 m. Each hit is its own 0.46 s clip: noise, the racket sound at 0.20 s, and 100 to 160 ms later
its wall sound (`acoustic.synth.impact`, 3 to 9 dB louder than the racket in the onset detector's band, within
`acoustic/events.py`'s 3 to 20 dB for a front wall heard from behind).

**The worlds.** `MAIN` is the pre-registered one. `NULL` makes each label from a contact drawn independently of
the sound (S5 reuses each main session's sounds with fresh independent labels, which is that world). `MISMATCH`
is the sound model wrong on purpose (string bed 720 Hz, frame 150 Hz, a square-law frame, no torsion mode, a pop
that is not duller near the rim, a string ring that does not shorten, 40% jitter, 20 dB SNR, RT60 2.0, 1.6,
1.0 s). It was registered with the plan, before any validate result.

**Seeds.** Seed set 0 is the pre-registered run: main sessions 1000 to 1007, mismatch 3000 and 3001, confound
grids 5000 to 5002. Set 1 adds 100 to every seed. Development and the unit tests use seeds from 900000 up only.

**What changed during development (on development seeds, before the plan was committed).** What git shows: one
commit, 3160a51, holds the simulator, the estimator, the plan and the bars, and its message says it came before any
validate run; validate was first run after the next commit, f750d68. What I state, and git cannot show: before
3160a51, on development seeds only, I (1) dropped a correction for the floor's echo, because in this MOCK court the
42 ms window is mostly reverberation, which the floor echo does not colour, and dividing the whole spectrum by the
straight path's comb made the speed and distance moves worse on a development session; (2) ranked AUC by
prediction less the fold's intercept, after the null AUC's spread came out wider than expected (validate still
prints the raw pooled AUC, rows S2p and S5p); (3) widened the ridge grid's top from 1e3 to 1e5, after the null
fits chose 1e3 in most folds; (4) made the MOCK wall sound louder in two steps, ending at 3 to 9 dB above the racket,
because the repo's `acoustic.events` did not pair some loud hits' wall sounds, which dropped those hits. None of
these changed a bar, a world's racket physics or a seed set.

## 3. The checks

Commands, from `services/` (one thread):

    python -m soundprint.validate --synthetic                 # seed set 0, the pre-registered run
    python -m soundprint.validate --synthetic --seed-set 1    # every simulation again on fresh seeds

Both print MOCK numbers only, and both exit 1 because S5 fails. The final runs took 222 s and 220 s on one thread,
inside COMMON.md's 4 minutes but not by much. Row P1 gives the plan: 8 main sessions of 16 blocks x 40 hits, 200
null runs (40 pooled), and 3 confound grids of 30 contacts; P2 gives the seeds; W1 to W3 the window, bands and
grids.

What git shows: validate's first full runs (both seed sets) came after commit f750d68; commit f1f5521 then added
print-only rows (S2p, S5p, A6 to A10, P1, P2, W1 to W3) and the runs below came after it. What I checked: apart from
the new rows, S7's time and the run time, every printed line of the final runs is the same as in the first runs.

| id | what (MOCK) | bar | set 0 | set 1 | result |
|---|---|---|---|---|---|
| U | hits found and paired by acoustic.events | | 5120 of 5120 | 5120 of 5120 | REPORT |
| S1 | held-out R^2, ridge, mean of 8 [range] | >= 0.5 | +0.677 [+0.610, +0.735] | +0.661 [+0.637, +0.694] | PASS (F) |
| S1k | held-out R^2, k-nearest neighbours | | +0.621 [+0.535, +0.693] | +0.616 [+0.559, +0.667] | REPORT |
| S2 | AUC over 4 cm, ridge, mean [range] | >= 0.8 | 0.894 [0.884, 0.916] | 0.904 [0.889, 0.924] | PASS (F) |
| S2k | AUC, k-nearest neighbours | | 0.878 [0.865, 0.901] | 0.892 [0.863, 0.917] | REPORT |
| S2p | AUC by raw pooled predictions, mean | | 0.894 | 0.904 | REPORT |
| S2a | 4 cm call: balanced accuracy; off-centre | | 0.802; 41.2% | 0.811; 40.3% | REPORT |
| E | at grid's end: ridge penalty; k | | 0 of 128; 2 of 128 | 0 of 128; 0 of 128 | REPORT |
| S3 | speed 20 to 60 m/s: median move | <= 1 cm | 0.20 cm (90 of 90) | 0.30 cm (90 of 90) | PASS |
| S3r | S3 without the loudness lines | | 0.65 cm | 0.62 cm | REPORT |
| S4 | phone 3 to 9 m: median move | <= 1 cm | 0.47 cm (89 of 90) | 0.76 cm (89 of 90) | PASS |
| S4r | S4 without the distance correction | | 0.50 cm | 0.82 cm | REPORT |
| S5 | null: R^2 <= 0.02 and AUC 0.45 to 0.55 | >= 95% | 91.0% of 200 | 89.5% of 200 | **FAIL** |
| S5a | null: R^2 part; AUC part; mean AUC; sd | | 100.0%; 91.0%; 0.487; 0.029 | 100.0%; 89.5%; 0.490; 0.029 | REPORT |
| S5c | random scores: in band; sd (theory) | | 97.0%; 0.023 (0.023) | 96.0%; 0.024 (0.023) | REPORT |
| S5b | null, two sessions pooled: share; sd | | 100.0% of 40; 0.020 | 95.0% of 40; 0.024 | REPORT |
| S5p | null by raw pooled predictions: band; mean; sd | | 33.0%; 0.445; 0.036 | 31.0%; 0.448; 0.039 | REPORT |
| S5e | null: ridge penalty at grid's end | | 1917 of 3200 folds | 1908 of 3200 folds | REPORT |
| S6 | wall onset swapped in: refused; racket ok | all | 120 of 120; 40 of 40 | 120 of 120; 40 of 40 | PASS (C) |
| S7 | package tests, one thread | <= 25 s | 5.9 s | 5.8 s | PASS |
| M1 | mismatch world, retrained: R^2; AUC | | +0.515; 0.837 | +0.538; 0.852 | REPORT |
| M2 | main model on mismatch world: R^2; AUC | | +0.398; 0.839 | +0.415; 0.848 | REPORT |
| R0 | 5-7.5 against 1-3 kHz after impacts | | -3.5 dB (27 impacts) | -4.9 dB (29 impacts) | REPORT |

(F) favoured by construction: the MOCK model plants the features the estimator reads. (C) by construction: the
code checks the label. R0's real range is -10.8 to -17.1 dB (MEASURED, quoted in the printed row from
`acoustic/slowed.py`). Rows A1 to A10 print the planted sizes (ASSUMED) listed in section 2. Totals on both sets:
6 PASS (0 MARGINAL), 1 FAIL, 31 REPORT.

What the rows mean, in plain words:

- **S1 and S2 are favoured by construction.** The MOCK racket rings its strings for less time, excites its frame
  more and pops duller the further the ball lands from the sweet spot, and the estimator reads frame-band share,
  string-band share, the string-mode ratio, decay rates and brightness. The passes show that the whole chain works
  on MOCK clips: the repo's own onset finding and racket-wall pairing, the window, noise subtraction, the features
  and block-held-out ridge, through a reverberant MOCK court, per-block microphone tilt and string tension, and 25%
  jitter on every mode. They do not show that a real squash racket sounds like this.
- **S1k and S2k.** The k-nearest-neighbours baseline reads the same features a little worse than ridge.
- **S2a.** Calling a hit off-centre when its prediction is over 4 cm gets 0.802 and 0.811 balanced accuracy.
  41.2% and 40.3% of MOCK hits are off-centre, a share set by the ASSUMED contact spread.
- **S3.** With the contact and every random number held fixed, ball speed from 20 to 60 m/s moves the prediction
  by a median 0.20 cm (set 0) and 0.30 cm (set 1), against 0.65 and 0.62 cm without the loudness lines (S3r). The
  check is partly favoured by construction too: in the MOCK model speed changes brightness smoothly with loudness,
  which a straight line on loudness can take out. A real speed effect need not be so tidy.
- **S4.** Moving the phone from 3 to 9 m moves the prediction by a median 0.47 cm and 0.76 cm. The distance
  normalisation (the air-absorption correction) buys almost nothing (S4r: 0.50 and 0.82 cm). The features are
  ratios, and the MOCK court's reverberation carries the racket's own spectrum, so the phone's distance changes
  little; the floor-echo correction was dropped (section 2). In each set one contact of 90 was dropped because one
  of its clips (one per phone distance) could not be measured (most likely its racket sound was not paired; the
  output does not say).
- **S5 fails, on both seed sets.** Under the null, R^2 stayed at or below 0.02 in every run (S5a, 100.0%); the AUC
  band is what fails, 91.0% and 89.5% inside 0.45 to 0.55. The printed rows show why:
  - S5c: the same null labels ranked by random numbers stay in the band in 97.0% and 96.0% of runs, with an AUC sd
    of 0.023 and 0.024 against Hanley and McNeil's 0.023 for these class sizes. So even perfect null scores pass
    this bar at S5's session size only narrowly (97.0% and 96.0% against 95%).
  - S5a: the cross-validated null AUC is wider (sd 0.029 on both sets) and a little low (mean 0.487 and 0.490).
    Each held-out block is scored by a model fitted on the other blocks' labels, so the pooled held-out scores are
    not independent of the labels. That extra spread is what pushes runs out of the band.
  - S5b: with two sessions pooled (twice the hits) the share is 100.0% and 95.0% of 40 runs.
  The bar was not loosened. My reading is that a band of +-0.05 held in 95% of runs is too tight for block-held-out
  scoring at this session size (16 blocks x 40 hits), not that the model finds signal in noise (R^2 was at or below
  0.02 in every null run). On court the test uses a shuffle p value instead (section 4), which refits everything on
  each shuffle and so keeps its 5% level under this kind of scoring.
- **S5e.** Under the null the ridge penalty sat at its ceiling (1e5) in 1917 and 1908 of 3200 folds: with
  nothing to learn, the fit wants to predict the mean. On the main world it never touched either end (row E).
- **S6 passes by construction**: the code checks the event's label, the Hit's own events and the row's t_wall_s.
  The 40 racket onsets of the same hits were all accepted, so the check is not passed by refusing everything.
- **S7.** validate runs the package's tests in its own process (49 passed; 5.9 s and 5.8 s).
- **S2p and S5p (why the AUC drops the fold intercept).** On the main world the raw pooled AUC equals S2 to three
  places (0.894 and 0.904). Under the null it does not: only 33.0% and 31.0% of runs fall in S5's band, with a
  mean of 0.445 and 0.448. Leaving the intercept in would have failed S5 far worse, for a reason that has nothing to
  do with the sound.
- **M1 and M2 (the sound model wrong).** Retrained inside the mismatch world, ridge still gets R^2 +0.515 and
  +0.538 and AUC 0.837 and 0.852. The model trained on the main world and applied to the mismatch world keeps its
  ranking (AUC 0.839 and 0.848) but loses R^2 (+0.398 and +0.415). So a real racket needs its own labelled hits:
  a model fitted on one racket's sound will not carry its distances over to another.
- **R0 (the MOCK model against real recordings).** The repo's slowed-audio measure, run on MOCK clips, gives
  -3.5 dB and -4.9 dB, against -10.8 to -17.1 dB on the real 14 Nov clips listed in `acoustic/slowed.py`
  (MEASURED). MOCK impacts (the racket's pop and the repo's synthetic wall sound) are brighter than every one of
  those real ones. The MOCK model's high band is not realistic.

## 4. The pre-registered court test (report only)

- **Hypothesis.** On a session whose hits have contact points from `racket` (camera and watch) or `twoview`, the
  racket sound ranks off-centre hits (labelled over 4 cm from the sweet spot) above clean ones better than chance.
- **The labels are PREDICTED themselves.** racket's and twoview's contact points are model outputs, so this is a
  check of PREDICTED against PREDICTED: a pass says the sound agrees with the camera's estimate, not with the
  truth, and the labels' own error lowers the AUC the sound can reach.
- **Metric.** Held-out AUC (whole blocks held out, as in section 2), with a p value from 199 shuffles of the labels
  within blocks, every model refitted on each shuffle: p = (1 + shuffles with AUC >= the real one) / 200.
  Held-out R^2 of the distance is printed beside it as REPORT (row C2).
- **Pass bar.** AUC at least 0.70 and p below 0.05, with at least 40 labelled hits that have a usable racket
  window, in at least 3 blocks. The 0.70 bar and the 3-block rule were set in the code (`validate.py`,
  COURT_AUC_BAR, COURT_MIN_BLOCKS) before any court data existed; the 40-hit minimum is the spec's.
- **What falsifies it.** AUC below 0.70, or p at or above 0.05: exit 1, and the result is written as "the racket
  sound did not tell clean from off-centre hits on this session".
- **No verdict.** No session named, no hit table, fewer than 40 labelled hits with a usable window, or fewer than 3
  blocks: NOT RUN, exit 3, with "N of M hits with a label and a usable racket window". A NOT RUN row shows no AUC,
  R^2 or p value; any scores stay in the JSON only, under `scores_not_a_result`. It never exits 0 after comparing
  nothing. An unreadable input (a broken label file, a trial session's name) exits 2.
- **The label file.** Neither racket nor twoview writes per-hit contact points for a real session yet, so the file
  soundprint reads is a layout ASSUMED here (`soundprint/io.py`):
  `data/processed/frontier/<racket|twoview>/contact/<session>.json` holding
  `{"label": "PREDICTED", "hits": [{"hit_id": "...", "u_m": 0.01, "v_m": -0.02}, ...]}`, with (u, v) in metres
  from the sweet spot. Until one of them writes it, every session has 0 labelled hits.
- **Command**, from `services/`, once a session has its hit table and a label file:

      python -m soundprint.validate --real --session 2026-12-08-data1 --labels racket --json

  (use the real folder name). Exit codes: 0 PASS, 1 FAIL, 2 input error, 3 NOT RUN. Inputs from real recordings
  are MEASURED, the phone distance is STATED, the labels and every score are PREDICTED (MOCK when an input is MOCK).
  It never opens `data/processed/trials/`, and refuses a session named as a trial.
- **Today** (8 Dec, in this container) `python -m soundprint.validate --real --json` prints
  `C1 ... 0 of 0 hits with a label ... NOT RUN` and exits 3, because no session was named; with
  `--session 2026-12-08-data1` it prints the same row, because that session has no hit table here. No session in
  this container has a hit table or contact labels.

## 5. Limits and assumptions, most serious first

1. **No real data.** Every number in section 3 is MOCK. Nothing here says a real squash racket's sound carries
   its contact point. S1 and S2 are favoured by construction: the MOCK model plants what the features read.
2. **The MOCK sound is not checked against a real racket.** Every modal frequency, amplitude law, decay and
   jitter is ASSUMED (tennis values from Brody, Cross and Lindsey (2002) set only the order of size). R0 shows
   MOCK impacts are brighter than every real 14 Nov clip on the repo's own measure. The planted contact effects
   (frame energy growing with |u|, string ring shortening near the rim, a duller pop) are the folk description in
   the spec, not a measurement.
3. **S5 fails** at 16 blocks x 40 hits on both seed sets (section 3). A real labelled session will be far smaller
   (40 hits is the minimum), where a null AUC wanders even further from 0.5. That is why the court test is judged
   by a shuffle p value and a 0.70 AUC bar, not by S5's band.
4. **Court labels are PREDICTED.** racket's and twoview's contact points are estimates with their own error bars,
   so the court test is PREDICTED against PREDICTED. The label file's layout is ASSUMED, and neither package
   writes it yet: until one does, `--real` can only say NOT RUN.
5. **The distance normalisation does little,** and the floor-echo correction was dropped on development seeds
   (section 2). In the MOCK court the window is mostly reverberation, each hit's reverberation is drawn afresh
   (ASSUMED; a real court's response from one spot to one phone repeats far more from hit to hit), and the
   reverberation level comes from the textbook critical distance with an ASSUMED 300 m^3 court and RT60. If real
   windows are mostly direct sound, the floor echo will colour them with the phone's distance and S4 may not hold.
6. **What is predicted is narrow.** Only the distance from the sweet spot, not its direction (u, v). The sweet spot
   is put at the string bed's middle and the contact spread (sd 3.5 cm along, 2.5 cm across) is ASSUMED. One
   forehand drive, ball speeds 20 to 60 m/s, a phone behind the player.
7. **Changes made on development seeds before the plan** (section 2): the floor-echo correction dropped, the AUC
   ranked without the fold intercept, the ridge grid widened, the wall sound made louder. git shows only that they
   are in the first commit, 3160a51, not the order in which they were made.
8. **Not built.** No writer for the contact-label file (that belongs to racket or twoview). Nothing in Ghost uses
   these predictions, by design. No per-racket or per-string-tension calibration across sessions (M2 says one is
   needed). The real-session reader (`io.real_hits`) is tested only on MOCK sessions written to a temporary folder
   as .wav clips, never on a real phone clip, and the `--labels twoview` path has never seen a file. S7's timing
   depends on the machine's load.
