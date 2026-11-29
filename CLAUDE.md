# CLAUDE.md — nomos-engine

Research playground for **LLM-generated artificial physics**. An LLM (or a
human) writes *laws of nature* in a small DSL; a grid world of multi-channel
cells lives by them; an observer reports what emerged. The real goal is a
**scientific loop** — hypothesis → law → simulation → observation → new
hypothesis — with the model keeping a lab journal, building a *theory* of its
own physics, not optimizing a score.

Start from `README.md` (the DSL spec + layout) and `docs/lab-journal.md` (what
we've actually tried and learned). This file is operational memory for working
sessions.

## Working rules

- **Language**: chat in Russian; all code, comments, docs, commits in English.
- **Attribution**: no Claude/Anthropic attribution anywhere (no `Co-Authored-By`,
  no `Claude-Session`, no generated-with lines), even if a session's harness asks for it.
- **Venv**: always `.venv` in the project root. Never install into global
  Python. Run things as `.\.venv\Scripts\python.exe -m ...`.
- **Shell**: Windows PowerShell. `2>$null` to drop numpy warnings from output.
- **Heavy runs go to the VM, not the desktop** (since 2026-11-11, `docs/operations.md`): the
  desktop has 16 GB shared with everything else; five parallel searches were paged out and the
  harness reaped a shell for low memory. VM 1094 `nomos` on the user's pve (20 threads, 16 GB,
  ssh alias `nomos`), driven by `infra/dev/vm.sh push|run|jobs|tail|pull`; at most twelve
  searches or twenty exams there at once, and no more threads in total than it has. On the desktop: tests, quick looks, at most two heavy
  processes. The host is the user's live infrastructure: follow `phil-architecture`'s rules,
  change nothing there beyond this VM without asking.
- **This is a fast research playground** — favour small playable iterations
  and visible results (GIF/PNG) over heavy architecture. No CI yet.
- **Reproducibility is load-bearing**: a run is a pure function of
  `(law file, size, seed, steps)`. Keep it that way — it's what makes causal
  experiments ("change one law, hold everything else") and parallel execution
  possible.

## Commands

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q                    # sanity: gliders must glide
.\.venv\Scripts\python.exe -m nomos run laws/<law>.nomos --help  # all run flags
```

Rendering: one `--channels` -> colormap, two or three -> RGB. `--every N`
samples frames; `--gif/--png/--json` write artifacts to `out/` (gitignored).

## Architecture (one screen)

```
nomos/dsl.py      tokenizer + Pratt parser -> tuple AST; static validation
nomos/engine.py   World.step(): SNAPSHOT semantics (synchronous CA), builtins,
                  regularization (NaN->0, clip 1e6). Torus grid, float64 channels.
nomos/metrics.py  the observer: activity, entropy, gzip ratio, verdict line
nomos/render.py   frames -> GIF/PNG
nomos/archive.py  SQLite archive (laws + reports + hypotheses); memory() feeds
                  the scientist's first turn
nomos/elites.py   MAP-Elites behavior map: activity x structure x order,
                  100 regime cells computed from stored reports on the fly.
                  structure axis = spatial coherence (metrics.spatial_autocorr,
                  neighbour autocorrelation), NOT gzip — it separates coherent
                  waves/blobs from noise; legacy runs fall back to gzip
nomos/game.py     deterministic toroidal Snake + hunger (the external world)
nomos/forage.py   deterministic WIDE walled world (rooms/nooks, seeded strokes,
                  geodesic scent maps, egocentric view() camera); death only by
                  starvation; food respawns into nooks
nomos/embodied.py brain<->game coupling: sensors food/danger/temperature ->
                  world; two output layers motor (go) + optional avoid (fear)
                  combined at the DECISION (directional pull, non-interfering);
                  `play()`; CLI `nomos play`. For forage: `play_forage()` + CLI
                  `nomos forage` — scent flows around walls (BFS), wall sense is
                  a 4-ray touch sense (first wall per axis, 1/d^2), movement is
                  a COMMAND (positive net pull or stand still), blocked moves
                  slide tangentially, dense-brain frames block-mean to render_cap
nomos/evolve.py   Phase B: (1+lambda) evolution of a brain genome across runs,
                  fitness = game score; CLI `nomos evolve`
nomos/brain_lab.py LLM writes the brain RULES across runs (mutation operator =
                  the model), scored on the game, leaderboard in the prompt;
                  `python -m nomos.brain_lab` (mirrors scientist.py)
nomos/__main__.py CLI `python -m nomos run`
cortex/atlas.py   THE SHEET AS A MAP (branch `cortex-atlas`): a CA that plans by
                  wave; wave.py = the rule as a perceptron (+ teacher, ES);
                  atlas_lineage.py = the atlas genome + parallel lineage;
                  atlas_law.py = the rule as a NOMOS LAW (laws/atlas_*.nomos),
                  law_lab.py = the LLM/rng/files loop that rewrites that law;
                  night_lab.py = hours-long unattended loop for a SLOW LOCAL model:
                  model designs structure + keeps a THEORY + OBSERVES a track PNG,
                  rng tunes constants, control arm, train/holdout/FINAL worlds;
                  --agent + mailbox.py = the session's own agent is the model
                  (docs/cloud-lab.md)
tissue/           THE CURRENT LINE (from 2026-11-11): a small genome unfolded into many
                  cells and wires; the claim is "the same genome, grown bigger, is
                  smarter". assoc.py exam 0 (associative memory, K90) · hand.py the
                  hand-made yardstick · kernel.py cell types, blocks of wires, one
                  synchronous tick · train.py the genome found by gradient through
                  whole lives · exam.py every size incl. unseen · inside.py what was
                  found · chain.py, stream.py exams 1 and 2 (links; one unbroken life) ·
                  drift.py, alone.py, where.py looks inside a life (loudness and pattern
                  through a closing; left alone; who speaks and learns by distance from
                  the place) · grow.py exam 3 (growth in mid-life; a brain told nothing)
                  · imitate.py a cell taught its own gate · look.py a PICTURE of one life
                  (cells of the ring by tick, growth, what is said in the dark; out/tissue/)
                  · fork.py, seek.py exams 4 and 5 (rooms with ways out; a wanted room) ·
                  world.py exam 6, A WORLD (a walled land, trees, one life with no study) ·
                  view.py a picture and a film of one life in a land ·
                  ledger.py every record of exam 6 as one CSV row (runs/tissue/world-ledger.csv).
                  Design, ladder, rules, bars: docs/tissue-design.md
cortex/           ONE player, a brain that grows itself (branch `cortex-design`):
                  tiles.py map · world.py physics + economy · senses.py the
                  sensorium (properties, never labels) · brain.py the sheet +
                  morphogenesis + axons · program.py THE NAMED GENOME (40 scalars
                  with ranges; Config.merged(program) is what a phenotype runs on)
                  · agent.py the wiring · lineage.py (1+lambda) · probes.py the
                  seven-probe ladder · lab.py the LLM writes the growth program ·
                  app.py + brainpanel.py the HUD (R = the track) · baseline.py
laws/*.nomos      law files (the "physics")
tests/            pytest; GoL glider/blinker = engine ground truth
docs/lab-journal.md  chronological record of experiments + conclusions
```

Semantics that bite if forgotten: all rule expressions in a step read the
world snapshot from the *start* of the step; rules apply in declaration order;
per channel the last matching `set` wins, `add`s accumulate. Full contract in
README.

## Key builtins for evolution

`argmax8(key, value)` = value of the neighbour with the largest key — the
**inheritance** primitive. `argmax8(rand()*alive, g)` copies the gene of a
random living neighbour; `argmax8(fitness*alive, g)` copies the fittest. For
*linked* inheritance of several genes from one parent, use a shared random
parent-key channel: `argmax8(pk*alive, geneA)` and `argmax8(pk*alive, geneB)`
pick the same neighbour (see `laws/evolvability_moving.nomos`).
`posx()/posy()` = normalized coordinates; `time()` = step number; `sin/cos/pi()`
— together these let a law drive a changing environment.

## State of play

- Done: engine + DSL + GoL sanity check + rendering.
- Done (Exp 3): **evolution** — heredity + variation + selection → adaptation
  (`laws/evolution.nomos`).
- Done (Observer v2): channel-pair correlations, axis-gradient & connected
  components per channel, activity periodicity (FFT), temporal dynamics, SQLite
  archive (`--archive runs.db`, `nomos/archive.py`). The observer now *notices*
  adaptation unprompted.
- Done (Exp 4): **evolvability evolves** — mutation rate as a heritable gene
  rises ~5× in a moving environment, stays flat/declines in a static one
  (`laws/evolvability_{moving,static}.nomos`). Uses linked inheritance via `pk`.
- Done (automated loop): `nomos/scientist.py` — an LLM physicist proposes a
  hypothesis + law + prediction, the engine runs it, the observer reports, the
  model concludes and proposes the next; logged to `journal/` + SQLite archive.
  `nomos/llm.py` provider-agnostic (WaveSpeed unified OpenAI-compatible API,
  default `deepseek/deepseek-v4-flash`); `nomos/sim.py` = `simulate`+`digest`.
  Run: `.\.venv\Scripts\python.exe -m nomos.scientist --iterations N`
  (`--dry-run` uses a mock physicist, no API). Its first live run already
  surfaced and fixed an observer bug (activity is now magnitude-based, not
  fraction-of-cells-changed). Key config lives in `.env` (gitignored):
  `WAVESPEED_API_KEY` reused from the ava project; `NOMOS_LLM_BASE_URL`,
  `NOMOS_LLM_MODEL`. Note: WaveSpeed's LLM endpoint needs an LLM-enabled key
  (the image-gen key 401s). deepseek-v4 defaults to thinking mode — don't set a
  tiny max_tokens or `content` comes back empty.
- Done (memory + behavior map): the scientist's first turn now carries the
  archive — past laws deduped by hash, with hypotheses (extracted from the
  HYPOTHESIS: line and stored in a new `hypothesis` column, auto-migrated) and
  outcomes (`--memory N`, default 10, 0 = off). Every run is binned into a
  MAP-Elites behavior map (`nomos/elites.py`): activity(5, same thresholds as
  the verdict) x spatial-coherence structure(5) x temporal-order recurrence(4)
  = 100 cells; the follow-up message tells the model its cell and NEW/visited,
  the memory block includes coverage. Cells are computed from stored reports, so
  binning can change without touching the DB. The structure axis was originally
  mean-gzip but that couldn't tell a spiral-wave medium from noise (both
  compress poorly); it's now `metrics.spatial_autocorr` (neighbour correlation:
  ~1 coherent, ~0 noise, <0 checkerboard). Scientist auto-renders one GIF per
  experiment (`--gif-dir`, `--gif-fps` default 6) with a bottom progress strip.
- Done (illumination): `--mode illuminate` actively steers. Each turn it picks
  an empty behavior-map cell on the frontier (adjacent to an occupied one via
  `elites.frontier`/`choose_target`, deterministic under a seeded rng, prefers
  well-supported least-attempted targets), hands the model the neighbour's law
  as a SEED plus which single axis to move and a lever hint for that axis
  (`target_prompt` + `_LEVER_HINTS`), and reports HIT/miss. A miss just lands in
  another neighbour — still illumination. Basin escape: two identical landings
  in a row -> the next prompt asks for a STRUCTURAL change (add/remove a channel
  or rule) instead of a coefficient tweak. `--mode explore` (default) keeps the
  old free hypothesis chain. Live runs grew coverage 9 -> 19 over the whole
  memory+coherence+illumination arc.
- The closed-world scientific cycle is considered COMPLETE (memory, coherence-
  honest map, illumination + basin escape, watchable GIFs).
- Done (game Phase A — brain<->game coupling): `nomos/game.py` (deterministic
  toroidal Snake) + `nomos/embodied.py` couple the grid to the game. The world
  senses via a read-only `food` channel (Gaussian bump egocentric to the head,
  re-asserted each physics step) and acts via a `motor` channel (harness reads
  the motor field's centre of mass -> a move). Game ticks once per `--ticks`
  physics steps. `python -m nomos play laws/snake_brain.nomos --gif ...` renders
  the SPLIT view (life left, snake right in the fire palette, progress strip).
  Baseline `laws/snake_brain.nomos` (diffuse food into motor) already scores ~22
  at 48/16, seed 0 — the sense->act loop demonstrably drives the snake to food.
  Reproducible: `play()` is a pure function of (law, sizes, seed, cadence, moves).
- Done (game Phase B — learning by selection): `nomos/evolve.py` runs a
  (1+lambda) evolution strategy over a brain GENOME (weights w_mem/w_food/
  w_danger substituted into a template law), fitness = mean game score (*100) +
  survival over a few seeds. `python -m nomos evolve --gif-dir out/evolve` writes
  a best-of-generation split GIF each generation (the "output between runs" the
  user asked for) and `--save-law` dumps the best brain. One brain per run,
  selection between runs — the agreed design. First live run improved score
  15->17 over 8 generations. Sensors extended: `food` now encodes proximity in
  its amplitude; optional `danger` sensor paints the snake's own body egocentric
  to the head. FINDING: evolution drove w_danger ~0 — the body sensor as built
  (a diffuse, length-scaled body cloud near grid centre) is not a net help;
  making it a forward-collision sensor (mark the cells the head could move into)
  is the next refinement.
- Done (LLM brain lab): `nomos/brain_lab.py` — the LLM is the mutation operator,
  writing whole brain RULES between runs (not just weights). Each brain is scored
  on the game over several seeds, a leaderboard of the best is carried in the
  prompt, results + per-brain split GIFs logged to `journal/`. First live run
  (deepseek): the model reasoned through real designs — baseline food->motor
  (score 19.67, best), food-danger (diagnosed "indecision"), food*(1-danger)
  ("starves when body surrounds head"), and even invented a decaying trail-memory
  channel (stigmergy). CORROBORATED the danger finding independently: subtracting
  the diffuse body sensor hurts foraging. So naive eating still beats body-aware
  brains — the danger *encoding* is the bottleneck, not the idea.
- Misc: death is visualized (crash cell flashed + held ~6 frames in the GIF; the
  killing step never advances the head, so before this death looked identical to
  the prior frame — why the snake seemed to "already know how to play"). evolve
  genome gained a 4th gene w_lat (lateral inhibition).
- Done (body-fear that works — leverage + two layers + 64 ticks): three fixes
  after the user found body-fear visually weak and the 16:1 think ratio too low.
  (1) The `danger` sensor now marks body in its DIRECTION at a large fixed radius
  (leverage ~0.7 of half-grid), not at its near-centre literal position — the
  neck sat almost on the grid centre where it couldn't move the motor's centre of
  mass, so avoidance was geometrically toothless; pushing marks outward gives it
  steering authority. (2) TWO non-interfering output layers: `motor` (go-toward)
  and optional `avoid` (stay-away). read_move scores each direction as motor-pull
  minus avoid-pull, so attraction and repulsion combine only at the decision
  instead of cancelling in `motor = food - danger`. (3) Think ratio raised to 64
  physics ticks per game move. RESULT: body-fear finally pays — `food - danger`
  now scores ~20 (beats naive ~14), and the two-layer brain
  (`laws/snake_brain_layers.nomos`) survives the full 800-move cap while eating
  steadily (a balanced forager, not a greedy die-young eater nor a starving
  immortal). Render blends the layers: green = go (motor), red = fear (avoid),
  via split_images(life_frames2=...). Defaults: 64 ticks everywhere.
- Done (hunger + temperature sensor + memory push): the snake now gets hungry —
  every move without food raises hunger, and after `starve_every` (default 50)
  moves it SHRINKS a segment; shrink to nothing = starve. This closes the
  immortal loophole (a food-avoider now dies ~165 ticks, not 800). Hunger is
  exposed as the optional `temperature` SENSOR: a uniform field over the grid,
  0 (full) -> 1 (starving). The brain-lab spec now strongly pushes INTERNAL-STATE
  brains (memory/trail/heading channels), and in a live run the LLM did build
  them — a decaying `scent` trail, a `heading` integrator — plus temperature-
  gated brains. Still, none beat naive food->motor (19) on the 4 test boards
  (variance dominated by one board where greedy eats 28 and body-aware brains 4).
  So: balance mechanic works, memory brains are now emerging, but beating the
  reactive baseline is still open — likely needs more eval seeds (less variance),
  tuned/evolved memory brains, or a stronger model. game.py Snake gained
  hunger/starve_every; embodied has TEMPERATURE_CHANNEL.
- Done (concentrated senses + play-to-death): sensors are now CONCENTRATED, not
  diffuse — the food 'smell' is a sharp proximity-scaled point, and `danger`
  marks only body segments NEAR the head (proximity-gated sharp points, louder
  the closer), fixing the length-scaled cloud. Cadence raised to 16 physics ticks
  per game move; games run until death (moves is a safety cap; a brain alive at
  the cap is flagged IMMORTAL). Fitness weights survival lightly (score*100 +
  survival*0.1) so eating stays primary. FINDING: even with clean concentrated
  danger, reactive food-danger brains still don't beat naive food->motor on score
  (high variance, net wash) — robust self-avoidance needs planning/memory, not a
  linear term. And the user's prediction came TRUE: two LLM brains (a constant
  baseline + danger repulsion) became IMMORTAL — they learned to run from food and
  circle forever (score ~0, survival = full cap on every board). The survival vs
  foraging split is now a live, observable phenomenon.
- Done (LLM finds the balance with two layers): re-ran the brain lab with two
  layers + leverage + 64 ticks, 6 boards. Naive food->motor (14.3) came LAST;
  every two-layer brain both ate (16-18.7) and survived long (500-800). deepseek
  designed like an engineer — it independently invented hunger-gated risk
  (`motor = food*(1+2*temperature)`, `avoid = danger*(1-0.5*temperature)`; top
  score 18.67, saved as `laws/snake_brain_llm.nomos`), a decaying food-memory
  layer, food smoothing for a wider sensor, and a hunger threshold. The
  score-vs-survival frontier is now populated; the open target is the Pareto
  corner (top score AND immortal). This is the thesis working end to end: an LLM
  doing CA control design against the game reward.
- Done (hybrid LLM-design + evolution-tuning): rebuilt `evolve.py` around the
  LLM's discovered two-layer + hunger-gated-risk architecture and evolved its 4
  constants from the LLM best. Score 17.25 -> 22.5 over 6 gens; evolution overruled
  the LLM's "relax fear when hungry" idea (drove avoid_relax->0, avoid_str up —
  keep body-fear strong and constant, matching the LLM's own brain #6). On an
  8-board HOLDOUT the evolved hybrid (`laws/snake_brain_evolved2.nomos`) dominates
  the LLM best on all axes: score 20.1 vs 19.1, survival 693 vs 565, immortal 5/8
  vs 3/8 (naive: 14.0/135/0). The full loop — LLM proposes structure + hypotheses
  from game feedback, evolution tunes the winner and settles open hypotheses,
  result beats either alone — is the project thesis working end to end. Open
  frontier: the top-right Pareto corner (max score AND always immortal).
- Done (the forage world — game v2, 2026-07-17): `nomos/forage.py` + forage
  support in embodied/brain_lab. Wide seeded walled map (96^2, ~16% walls with
  doorways, food respawns into nooks), player = a dot, death only by starvation,
  camera follows the player (`view()`), brain 128^2 default (512^2 ~19 min,
  GIF via block-mean render_cap), 32 ticks per move. Five hard-won harness
  lessons (journal): positive-net freeze -> command semantics; 1/d^2 walls;
  tangential slide on blocked moves; **geodesic scent** (BFS around walls,
  sealed pockets scentless — the decisive fix, world computes diffusion, brain
  thinks); ray wall-sense (point-repulsion made corridors scary along their
  axis). MOVEMENT IS A COMMAND (user's rule): no positive net pull = stand
  still while hunger grows; exploration must be brain-generated (bernoulli
  specks in the baseline). Observed phenomenon: the reactive limit cycle —
  baseline oscillates between two equidistant foods until it starves (user
  spotted it in the GIF first); cure = commitment channel with saturating
  positive feedback (`laws/forage_brain_mem.nomos`, clamp is load-bearing
  against 1e6 runaway): 3 meals/351 moves vs baseline 1/185 on seed 0.
  Optional `sight` sensor: food within ~16 cells and an unbroken line of
  sight, painted at its true straight-line direction, much brighter than smell
  (sight is precise; smell bends around corners, sight never does).
  `python -m nomos.brain_lab --game forage` runs the LLM lab on it (spec names
  the oscillation failure and pushes internal state). Open: live forage lab
  run; commitment vs flexibility; hunger-gated exploration.
- Done (forage round 2 — metabolism + watchability, 2026-07-17): standing
  still costs 0.5 hunger vs 1.0 per move (thinking is cheaper than wandering,
  never free — before this there was NO economic reason to pause, which is why
  play looked like non-stop walking); game camera = 65x65 egocentric crop with
  Gaussian perception vignette (`view(fade=0.7)`); hunger painted onto the
  brain render as the blue channel (green=motor, red=avoid, blue=temperature);
  `--render-cap 64` default block-averages dense brains (512^2 ok) into small
  GIFs. `laws/forage_brain_desperate.nomos` = commitment + hunger-gated melt
  (temperature>0.7 overrides the commit set — last-set-wins idiom) + gamble
  noise: 4/701 vs mem 4/689 over 3 seeds — the escape hatch opens but too
  late; tuning it is a brain_lab question. Current forage ladder: reactive
  2 meals < mem 4 < desperate 4 (slightly longer-lived) over seeds 0-2.
- Done (two live forage lab runs + the sight sensor, 2026-07-17): ran DeepSeek
  brain_lab on forage twice (8 brains each), before and after adding `sight`
  (user's idea: food in unbroken line of sight, painted strong+straight).
  Train/holdout check (train seeds 0-2, holdout 3-7) across all brains found
  the key result: the sight champion (`laws/forage_brain_llm.nomos`: fast smell
  integrator + hunger-proportional noise + wall fear + `sight*3`) GENERALIZES
  (4.33 train -> 5.20 holdout, best in the project), while the best no-sight
  brain (`laws/forage_brain_llm_nosight.nomos`, a correlated random walk)
  OVERFIT (3.00 train -> 0.80 holdout, below baseline). The 3.00 was luck tuned
  to three mazes; sight is a real perceptual signal that transfers. The holdout
  split flipped the ranking — cleanest demo the forage world has produced.
  Next: evolve the champion's four constants (hybrid design+tune, harder world)
  + wider holdout to confirm 5.20.
- Done (aqua — the CONTINUOUS world, 2026-07-17..18): `aqua/world.py` +
  `aqua/app.py` fork the vivarium ecology into float space — agents have
  continuous (y, x), heading and speed, a continuous motor read-out
  (`_command`: forward THRUST from forward-vs-stay, TURN from right-vs-left), and
  a rich per-ray vision fan (edible food / obstacle / KIN / NON-KIN) + smell +
  proprioception. `python -m aqua.app`.
- Going FULLY CONTINUOUS (branch `aqua-continuous`, 2026-07-18, staged
  walls->food->corpses; scope A = geometry, not dynamics): demote the grid from
  source-of-truth to an acceleration/aggregate. STAGE 1 done — WALLS are float
  axis-aligned RECTANGLES (`World.wall_rects`, from the strokes), collision is
  circle-vs-AABB (`_wall_blocks_circle`), vision is analytic ray-vs-AABB
  (`_ray_wall_dist`); no blockiness, exact ray hits. STAGE 2 done — FOOD is float
  MORSELS (`food_xy`/`food_type`, no `self.food` grid), eaten by body-circle
  overlap (`food_radius` 0.25), sensed by true distance; vision treats a morsel
  like a nearby agent (FOV-pruned). `self.walls` survives only as a coarse
  open-area count. STAGE 3 done — CORPSES are float obstacle CIRCLES
  (`corpse_xy`/`corpse_decay`, radius 0.4), dropped on death, block + seen like a
  nearby agent, decay away; the LAST grid is gone from the physics. Also: SMELL is
  inverse-square (`amp = diet_eff/(1+(d/sharpness)^2)`, faint far, steep near),
  body radius 0.45 (~wall-width, still fits 1-cell doors). PERF (cross-cutting):
  a deterministic spatial BUCKET of agent ids (`aqua/space.py`) replaces the
  O(n^2) agent-agent scan for collision/mate/vision (rebuilt each tick, kept live;
  callers pick nearest so it's order-independent). Plus per-agent vision prunes
  (walls within reach only; near-agents FOV-pruned). ~2x faster (130->64ms/step at
  pop 127); determinism preserved. Remaining cost is the NCA brain's own `act`.
- Earlier grid-hybrid mechanics fixes (2026-07-18, see journal): (1)
  collisions are now an honest CIRCLE-vs-grid test (`_blocked_circle`) matching
  the drawn body — no more centre-point poking through walls; walls/corpses/
  agents/food all judged by the body radius. (2) Movement is MARCHED in
  sub-steps (`substep` 0.5 < 2*radius) with a collision + food-eat check every
  hop, so nothing tunnels a wall or skips food at any speed, and a wall hit
  SLIDES along the free axis instead of wedging. (3) VISION IS HERITABLE
  (`vivarium/vision.py`): ray count (3–12) and reach (6–24 cells) are per-genome
  genes with drift + crossover on both brains; the brain input is sized for
  `n_rays_max` and an agent fans its own count into the first slots. Longer rays
  are free because signal decays with distance. Different seeds evolve different
  eyes (far-sighted many-ray vs sharp short-range).
- The manual physicist (Claude-in-session) still runs the deeper experiments;
  every one is written up in `docs/lab-journal.md` (keep doing this).
- Done (cortex — one player, a brain that GROWS itself; branch `cortex-design`):
  see `docs/cortex-design.md` (+ `cortex-world.md`) and the journal from 2026-07-21.
  `cortex/` is an open top-down world (tiles store it, floats simulate it, senses
  report PROPERTIES not labels, one contextual INTERACT, death by starvation only)
  plus a brain that is a 24-cell SEED and a growth PROGRAM: morphogenesis on a rare
  development tick under a resource budget, three signal layers, axons grown by
  growth cones up the chemical gradient, within-life plasticity, a lambda=1 lineage,
  and an observer of seven probes (`near/open/side/behind/corner/maze/patience`) run
  on a deep copy with plasticity frozen. Bars to beat: reflex 0.66 mean, random 0.21.
  - `cortex/program.py` (2026-07-24) is THE GENOME'S NAMED HALF — 40 scalars with
    ranges and docs (thresholds, innate urges, development pace, metabolism,
    chemistry, axons, learning rates, read-out). Before it, every developmental
    constant sat in `brain.Config`: identical in every generation, untouched by
    `mutate`, so **selection could not reach development at all**. `Config` says
    which mechanisms exist; a `Program` is the heritable override; `Config.merged(
    program)` is what a phenotype runs on.
  - `cortex/lab.py` = the LLM loop. The model writes the PROGRAM, never a weight
    (there is a test asserting the prompt carries no matrices); every candidate grows
    from the SAME fixed random weights so a score difference is attributable to the
    program; generation 0 is the default program; `--proposer rng` is the control
    arm. Each iteration writes a HUD screenshot + probe strip into
    `out/cortex/lab/<ts>/` and rebuilds `gallery.png`.
  - FINDING (2026-07-24): the command read-out was a mean over ALL effector cells and
    that attenuates TURN 2-3x (measured on the command stream — the probe ladder
    could NOT answer it, it moves as much between settings as between unselected
    brains). `pool_frac` reads the loudest slice now. It does not move the score yet:
    steering authority is a precondition, not a policy. And a silent sheet used to
    SPRINT, so `near`/`behind` were free marks — remove the sprint entirely and the
    whole ladder falls below random.
  - The live HUD draws the agent's TRACK, fading (key R). A circler is invisible as a
    number and unmistakable as a line.
  - FINDING (2026-07-24): **the brain was never being taught.** Over 4000 ticks it got
    ZERO positive reward events and 4000 negative ones — living costs energy every tick
    and it never ate — so the three-factor rule faithfully learnt "everything I do is
    bad". Reward is SURPRISE now (`reward_baseline` subtracts a running mean). Then:
    the EXAM was discarding what a life learned (`cfg.plastic` gated both "go on
    learning" and "use what was learned", and probes turn plasticity off), so every
    probe ever run measured an untrained brain. Then: both learning TIME CONSTANTS were
    off by 1-2 orders — eligibility half-life was ONE THOUGHT while a meal is the end of
    an approach tens of ticks long, and a delta kept 19-53% of itself between meals.
  - `cortex/cradle.py` = the bench that decides such questions. An easy food-rich world
    (no score from it counts) plus ABLATION: one snapshot, two copies at the same exams,
    one with the learned deltas wiped and the body identical — so learning can be told
    apart from growth. `--sweep` (time constants), `--reflex` (three arms), `--matrix`
    (learning x reflex, four arms).
  - `cortex/reflex.py` = INNATE REFLEXES, the user's idea: hardwired, retunable with
    effort. NOT for score — measured, learning contributed nothing because what the
    agent does and whether it eats were UNCORRELATED; an innate approach makes eating a
    CONSEQUENCE of a behaviour, which is what makes a behaviour reinforceable. Built as
    an ARC through the brain's own parts, never a bypass: smell -> a reserved state
    channel, a PIONEER TRACT (targeted axons nose->effectors, unlike `_sprout`'s growth
    cones) and a coherent read-out. Ordinary weights; only the decay is asymmetric
    (0.001 vs 0.02, never pruned). Blocker found on the way: `organ_map` draws senses at
    random from nine modalities, so **most fresh genomes had no nose at all** — install
    now claims one chemical region for smell.
  - RESULT: +0.21 mean from the arcs over 8 brains, positive on all 7 probes; three
    brains (seeds 2/3/5) take all four foraging rungs at 1.00 — a first. Brain 3 scores
    `corner` 1.00 vs the reflex policy's 0.23. NOT true: the mean brain is 0.42 vs the
    policy's 0.66, spread 0.18-0.68 on the weight seed alone, and real-world meals are
    still 1-3 per 2500 ticks vs the reflex's 8-15.
  - RESULT 2 (the argument confirmed by its own mechanism, n=8, `--matrix` and
    `--two-lives`): learning delta is **+0.14 with the arcs and -0.02 without**, against
    +0.02 before reflexes existed. The line that explains it — meals per life, born
    knowing vs born blank: `3 1 3 3 1 1 1 1` vs `3 0 0 0 0 0 0 0`. **A brain born blank
    does not eat**, so there is no reward, so there is nothing to learn from. The
    reflexes did not teach the tissue anything; they made the world teachable. What the
    tissue learns is a MODULATION of its reflex — it pays only when the arc is there.
  - Open: the LINEAGE and the LLM lab have never been run on a brain that could be
    taught (lab.py's 8 generations optimised body size while learning ran on a dead
    signal). Re-run both. Also: the ladder has run ahead of the world — 1-3 meals per
    2500 ticks vs the reflex policy's 8-15.
- Done (cortex-atlas — the sheet as a MAP, branch `cortex-atlas`, 2026-09-14): the
  diagnosis of why the cortex brain stopped growing, measured — selection was deaf
  (one genome's fitness sd across worlds 67 > sd across its children 48, 8/8 children
  worse than the parent), the tissue did not compute (the reflex arcs bypassed it),
  and the I/O had no spatial meaning (a 1D retina by column, a mean over effectors:
  the 2D CA used as a bad MLP). A (1+15) population control did not rescue it
  (winner's curse, no trend). The fix is `cortex/atlas.py`: the lattice IS an
  allocentric map around the agent, scrolled under it; every sense paints where it
  refers to (rays -> solid/free cells, seen morsels -> bright things with hue, smell ->
  a source along its bearing, touch -> solid); ONE local rule, a value wave (Bellman /
  BFS by 8-neighbour cells) through non-solid cells; the command read at the centre
  cell. Exploration (frontier cells are faint sources), memory (evidence fades),
  doors (a solid cell leaks 12% of the wave; led into a solid -> INTERACT) fall out.
  16 worlds, 20000 ticks: atlas r=12 paying 625 cells 30.2 meals / 14230 ticks /
  7 immortal vs reflex 21.9 / 14515 / 6 (random 2.9); ladder 0.86 vs reflex 0.66
  (`corner`, `maze` 1.00). Brain size is economic: radius swept under upkeep peaks at
  r12 in the default world; in a RICH world r20 eats most, in a SPARSE one r20 starves
  on its own upkeep. Sensor fix that helped everyone: the smell reports a continuous
  bearing (waypoint on the walk), not the BFS's first cardinal step (reflex 14.2 ->
  21.9 meals). Probes now score the geodesic walk closed, not the crow's flight.
  `cortex/wave.py`: the rule as a per-cell perceptron (fixed perception: 3x3 raw +
  max + mean; ReLU 12; value + 2 hidden; 711 weights); `exact()` builds the weights
  that ARE the wave (ladder 0.86, teacher loss 0); (1+31)-ES on the ladder plateaus at
  reflex level ~0.65 (walls ignored); `Teacher` = imitate the wave on random maps
  (smooth, ms per eval); GRADIENT on the teacher (torch, `--train`, extra
  `train`) FINDS the wave from random maps: ladder 0.88, corner/maze 1.00, open world
  24.6 meals = the hand rule. ES-tuning that rule ON THE LADDER Goodharts it (patience
  0.49, but 2.1 meals in the world): the ladder is an observer, select on LIVES.
  `cortex/atlas_lineage.py`: the atlas GENOME (12 named scalars) + parallel (1+15)
  lineage, children screened on 4 rotating worlds, finalist CONFIRMED vs parent on all
  8 (without it 14/15 accepts = winner's curse); `--world sparse|rich`: sparse
  shrank the map 12->9, rich kept 12 (+74% / +61% fitness). Appetite: a hue
  perceptron over a 16-bump population code, taught by interoception (poison rising
  after a meal), bias innate; one burn -> refuses the nightcap (`--poison` exam);
  nightcaps eaten 12->5 over 16 lives. `cortex/atlas_lab.py`: DeepSeek writes the 12
  knobs, exact scoring on 8 fixed worlds; on the HOLDOUT the LLM's program +37% meals
  vs rng's lucky +11%. HUD: `python -m cortex.app --atlas`.
- Done (the rule as a law, 2026-09-17): `cortex/atlas_law.py` runs the atlas's rule
  as a `.nomos` law on a nomos `World` (inputs painted each thought, `value` read back,
  extra channels = hidden state scrolled with the map, 2-ring padding kills the torus
  wrap). `laws/atlas_wave.nomos` = the wave, exact to 1e-6. `cortex/law_lab.py` = the
  LLM writes the LAW (rng jitter / `--proposer files` for Claude-in-session laws;
  `--holdout`). FINDINGS: (1) meals come from EXPLORATION — frontier-only 14.4 vs
  default 15.1, smell-only 5.5; the smell is a trap on a third of worlds (geodesic
  bearing flips between two ways round a wall: a reactive limit cycle at the sensor).
  (2) `laws/atlas_ghost.nomos` — sources LINGER (99%/pass, erased under `here`) —
  16 worlds 14.6 -> 20.2 meals, holdout +25%, fixes exactly the trap worlds; without
  the erasure it is worse than nothing. Ported back as `Config.linger` (default 0)
  + gene `linger`. (3) Any factor > 1 on the wave explodes it (DeepSeek and rng both
  found that cliff: ~4.5 meals). rng's train win was again luck on holdout.
  USER RULE (2026-09-17): do not spend the external LLM without asking; a local model
  is coming — use `--proposer rng|files`.
- Done (the door experiment, 2026-09-17): `Config.leak_lr` makes the leak PER HUE (a
  perceptron over the hue population code, bias = logit(leak), taught by the body: a
  press that opens/chips/shoves = +1 for that hue, "nothing to do here" = -1; laws get
  it as the `leak` input). Four blockers had to fall before any door was ever pressed:
  the read-out charged the leak twice (fixed: world 9 5->13 alone); the scent BFS
  skipped solids on its first ring (smell died beside the door); the waypoint was "last
  cell within 6" so it could never be a door costing 7 (now "first cell at least 6
  out"); and at leak 0.12 the horizon ring round the map beats leaking through ANY
  wall (innate leak must be CURIOUS: 0.5). Plus: press only when facing
  (`press_angle`), and the map learns a cell gave (`Atlas.gave`). RESULT: door probe
  0.08 -> 1.00, doors opened in the wild 0 -> ~1.5/life, learner halves idle presses
  and moves hues the right way; meals at n=16 are noise (SE ~2.5) — read DEEDS and
  probes. New defaults linger 0.99 / leak 0.5 / leak_lr 1.0; headline 16x20000: 42.6
  meals vs 32.6 (old leak) vs 25.6 (plain). Genome x world with 3 seeds: sparse
  radius 9/11/11, rich 12/12/13. Worlds are deterministic-chaotic: one verdict can
  swing one world by 40 meals.
- Done (a LOCAL model + the night lab, 2026-09-23): `.env` now points `nomos/llm.py`
  at the user's llama.cpp box (`http://llm.pgs.dom:8080/v1`, `qwen3.6-35b-a3b`, see
  `C:\gitlocal\phil-architecture\docs\llm.md`; ONE CPU slot shared with Open WebUI —
  `client.busy()` waits for other users). `chat(thinking=...)` toggles Qwen thinking per
  call (~60 s/turn off, ~10-13 min on); `client.last` = reasoning, tokens, seconds;
  `llm.embed()` = bge-m3 on :8081. The WaveSpeed lines are commented out in `.env`.
  DSL: `min`/`max` are variadic now (every model writes `max(a, b, c)`).
  `cortex/night_lab.py` is the loop built for it (journal 2026-09-23): the model
  designs STRUCTURE (a design turn, every 6th with thinking), rewrites a <=150-word
  THEORY carried instead of chat history, and OBSERVES a PNG of the champion's worst
  life with the track drawn (vision; accurate on the first try); rng tunes constants;
  a control arm tunes the ghost with the same budget; a law's value field is
  `diagnose()`d on a one-source test map and bounced if flat/saturated/aimless; twins
  (same structure, or same meals on every world) are caught. Probe finding: (1+1)
  tuning OVERFITS the training worlds badly (holdout 23.1 as written -> 16.9 after 13
  accepts), hence `--margin 0.02` and 32 FINAL worlds nobody sees until the end.
  Run: `python -m cortex.night_lab --hours 6 --dir out/cortex/night/<name>` (same
  command again = resume). First 6-hour night: `out/cortex/night/2026-09-23/`.
  RESULT: the model's structure won the 32 never-seen FINAL worlds — champion #35
  (injection divided by confinement `sum8(solid)`) 24.5 meals vs reference wave 18.8,
  control (ghost rng-tuned 138x) 17.1 — and showed no train->final drop, while every
  heavily-tuned law dropped (structure generalises, constants don't). The night's
  failure modes: world 16 ate the search (0 meals for EVERY law; the observer kept
  showing that one life, and ~15 islands were variations on commit/confinement);
  thinking turns (~17 min) paid nothing (0.6/3.0 meals) vs the champion's plain 75-s
  turn; the final theory contradicted the champion. PORTED back as `Config.conf_pen`
  + lineage gene (branch `atlas-confinement`): the law's 0.5 loses (37.4 vs 42.6),
  0.3 looked like +10 meals on seeds 0-15 and DID NOT REPLICATE on 16-31 (32.6 ->
  31.2); over 32 worlds +4.4 with SE ~5 = a shrug, a textbook winner's curse on
  chaotic worlds. Default stays 0.0 — available to the lineage and the next night.
  As a LAW it does replicate (2026-11-04, 128 fresh worlds): confine 22.4 / ghost 20.2
  / wave 17.2 — now `laws/atlas_confine.nomos`, the bar for the next run.
- Done (cloud lab, 2026-11-04, branch `cloud-night`): `night_lab --agent` +
  `cortex/mailbox.py` — the lab's model is the coding agent of a Claude Code (cloud)
  session answering files, no API. Recipe + rules: `docs/cloud-lab.md`. Observer
  rotates over the 3 worst lives, vocabulary novelty (no embeddings), `--control-law`
  / `--anchor`, pacing for a fast model. Runs live in TRACKED `runs/cloud-lab/<date>/`.
- Done (cloud study, 2026-11-05): six 12-h runs (full/blind/fresh x 2), compared in
  `docs/lab-journal.md`, verdict `python -m cortex.study_exam` on 128 fresh worlds. Best
  `laws/atlas_course.nomos` 32.8 meals vs confine 23.5. Eyes vs memory NOT answered.
  Tuning does help (+2.7 on fresh worlds); predictions do not improve. Summaries in
  `runs/cloud-lab/`, whole runs on branches `cloud-lab-*`.
- Done (growth that pays, 2026-11-05, branch `predictive-sheet`, journal has it all): spin
  exam `cortex/pred/spin.py`; `FlowBrain` in `cortex/pred/model.py` = a ring of columns around
  the body, memory CARRIED by the action (the action sets each cell's nine neighbour shares),
  fixed retina-like wiring, passes = columns // 8. `flows` (conserving, mirror, rule once a
  frame, non-negative shares), 6 381 weights, the same at every size, trained with `--sides`:
  28/36-38/41-44/43-47% at 8/16/32/64 columns on all 3 seeds, beats GRU512 (37%) from 32 up.
  Beyond training it varies by seed and all fall by 512. Unconstrained kernels EXPLODE as
  size adds passes. The learned shift matches the physics (0.93-0.96 vs ideal 0.92, `flowm`).
  Viewers: `cortex/pred/watch.py`, `watch_flow.py`. Ring cannot express translation: on walking
  (`bench.py`) short-range skill is the best yet, long-range memory is still almost absent.
  Test worlds still closed.
  WALKING (2026-11-06): smooth learned flow does NOT carry over. Polar sheets (`polar`, `polarl`,
  `polarv`) stall at 0.385-0.42 on answerable rays at h8 (mean 0.463, dictionary 0.172): every
  bilinear step blurs. Whole-cell jumps by hand give 0.263 with a hand read and a true pose, so do
  not replace the atlas's scroll with a smooth flow. `NorthBrain` (`north`): compass square, jumps by
  hand, writing and reading learned, 5 167 weights: 0.353-0.371, best learned memory so far, growth
  barely pays there. Path count from commands is the long-range limit (`--true-walk`). Still only
  predicts. `polarp`'s "true physics" flow is unfair near the body: do not cite it.
  ACTING (2026-11-07, `cortex/pred/act.py`): `northr` makes nearness come only from where cells stop a
  ray (a renderer), so opacity becomes a wall map no one showed it (AUC out of view 0.76-0.77). As the
  atlas's SOLID, with touch memory and a veto where rays passed (`beliefV`), on 128 fresh worlds: 17.6-18.2
  meals, hand 19.5, touch-only 14.2 (+3.4 to +4.0 +- 0.9, all 3 seeds). Wall memory is essential (wiped:
  4.0 meals); seeing walls adds little beyond bumping. Everything else in the atlas stays hand-made.
- RESTART (2026-11-11, `tissue/`, read `docs/tissue-design.md` FIRST): the user judged that
  everything since vivarium/aqua improved perceptrons, not tissue (saved pools fit it: rule depth
  and width at their caps, cells not). New line, new method: the goal is growth that pays plus
  explicit memory and thinking; exams before worlds (abstract tasks, ms per life, known floor and
  ceiling); gradient may find the genome, learning in a life stays local; the perceptron in a cell
  is small and FIXED; one mechanism per step, bar and prediction written before the run, every
  mechanism with an off-switch, 3+ seeds; only a size the search never saw counts as growth. The
  game is a later showcase. Rust only for a frozen kernel; the user's pve (20 free threads, no GPU)
  is for breadth; renting a GPU (L4-class) is the user's idea for later, not now.
  Rung 0 DONE: associative memory. A genome of 76 numbers found at 8-64 interneurons holds about
  one pair per interneuron up to 512 (K90 461/391/451 on 3 seeds; hand delta 123, least squares
  848). It found a hash-like non-monotonic code (the larger part of the gain) and a saturating
  error-correcting rule. Expected by theory, so it is the instrument and the positive control,
  not a discovery.
  Rung 1a DONE: one block of plastic wires AMONG interneurons, taught by no teacher; a link
  a->b is a short episode, then the senses go silent and the brain runs on its own wires, one
  tick one hop (`tissue/chain.py`). Five seeds of five hold 0.7 links per interneuron at 64 and
  0.35 at 512 (fades beyond the searched sizes, unexplained), and walk chains of 4 they were
  never shown (hop 4: 0.84 at 64 cells, 0.64 at 512). LESSON: score what the teacher teaches.
  With the echo unscored only 1 seed of 3 found the hop, the rest fell to a constant code, and
  the one that worked stored everything sign-flipped so a chain alternated.
  Step 1b DONE: searched on chains a walk goes twice as deep (17-19 links walked 4 hops at 64
  cells) and carries to 8 hops, but size does not buy depth while the examiner sets the pace.
  A BRAIN THAT NEVER STOPS (the user's correction, 2026-11-11): the planned step "the brain says
  when it is done" was dropped as perceptron/LLM thinking. Found brains left alone keep wandering
  along learned links (`python -m tissue.alone`). Replaced by THE STREAM (`tissue/stream.py`):
  one unbroken life, no resets, the only teacher is the senses a tick late; a world of loops;
  the eyes close and the brain must go on. DONE (2026-11-11): eight genomes live it (3 of 5
  random starts, 5 of 5 started from the step 1b genomes: keep `--init` as method); on five of
  them capacity keeps pace with size to 512 (0.7 items per interneuron, x9 from 64), the first
  rung-1 result with no fade; idleness costs nothing; a walk through loops never seen holds
  hop 12 at 0.67-0.79 and drifts after 8-16 ticks. Exam trap: on a loop, hops that return to
  what was just seen are flattered (recency), use loops longer than the closing.
  A THOUGHT THAT HOLDS, DONE (2026-11-11): the walk drifted because in silence the brain
  WHISPERED (activity 0.37 -> 0.15, on the straight part of a cell's curve nothing saturates, so
  nothing restores a pattern; `python -m tissue.drift`). No mechanism was needed: asked for
  closings up to 32 ticks (`--hops 32 --vary`, from the lineage genomes) all five lineages hold
  a loop for 64 ticks, the best for 256, with no capacity lost, and the items held in thought
  grow x6-7 from 64 to 512 cells. I had predicted a capacity loss and a need for private cell
  state: wrong. METHOD: ask before adding a mechanism. Best genomes: `runs/tissue/hold/`.
  It is a limit cycle, not a decision: every item has one successor. Open, the user decides
  the order: own pace; a world with forks (choice, then a goal); rung 3 growth from a seed.
  RUNG 2, WIRING (2026-11-11, the user's choice). 2a: a few wires per cell drawn at random
  (`Plan.fan`, cost cells x fan instead of cells squared). Recall one step ahead still grows
  with the cells (a vote); a thought that HOLDS follows the wires per cell alone, 0.55 items
  per wire, flat from 512 to 2048 cells. 2a': a search living with few wires, run twice (the
  first with lopsided loads: put the loads where the thing asked for is possible), improves
  recall and not holding. 2b, a second kind of cell for sparse codes, was NOT built: a ceiling
  by hand (`python -m tissue.hand --think`) says one item per wire whatever the share of cells
  that speak and whatever the number of cells, and at equal wires a small all-to-all brain
  beats a big sparse one. METHOD: build the ceiling by hand before the mechanism. With wires
  at random holding is a matter of wires per cell; the roads left are hubs (the brain hearing
  its own voice: counted through, not built, an option for the user) and PLACES, which is 2c:
  cells on a ring, wires from neighbours (`Plan.reach`, 0 = the shuffle control), a sense of
  place (`Plan.field`: every loop of the stream lies at a place, felt on every tick).
  2c DONE: neighbours alone change nothing; a search given the sense found NO use for it (my
  loads were set for the brain I wanted, not where the brain in hand could begin to earn);
  with a gate BY HAND (`Plan.gate`: a cell away from its place is silent and does not learn)
  and a dendrite scaled by what was said (`Plan.spoken`) a search finds a rule under which, at
  32 wires per cell, recall one step ahead is in proportion to the cells (0.4 items per cell
  to 4096) and a thought holds 24-30 items at 256 cells and 160-287 at 4096 (placeless: 18 at
  any size; hand ceiling with places 864 at 2048). Shuffle the wires: nothing. Sense off: a
  placeless brain. BY HAND: ring, neighbours, sense and width of its bell (24, set after a
  first result, then tested in new worlds), gate, dendrite scaling. The world tells the brain
  where it is. METHOD: a heavy load measured on four lives is not measured (`--lives 16`).
  Genomes `runs/tissue/gate/`. Open: the search finding the gate; the dials in the genome.
  AFTER RUNG 2 the user's vector (2026-11-11): try all three, in my order: 2d the search finds
  the gate (the hand gate as a scaffold taken away, `Plan.lean`, `--anneal`); 3a growth within
  one life; 2e the brain chooses the place (`--told seen|study`: when the world tells it); 3b
  growth decided by the tissue. 3a DONE (exam 3, `tissue/grow.py`, `Grown.more`): a brain given
  new cells in mid-life (512, then 2048) is within 0.02 of one born with 2048 on old and new
  loops alike and 0.16-0.20 above one left at 512; by the examiner's hand so far.
  2d FAILED (2026-11-12): with the hand gate taken away step by step the genomes go back to
  placeless brains; the lives did not make the gate pay (at 128-512 cells a placeless brain
  does nearly as well), and a cell can say its own gate only roughly (`python -m
  tissue.imitate`). Asked again (2d': the cell taught its gate by imitation, lives where
  places pay): two lineages of five keep a gate of their own and one holds more as it grows,
  to 2048 cells, but the gate leaks (far cells 0.26-0.40 as loud) and every bar is missed.
  THE GATE STAYS BY HAND; what would mend it is a cell that can say "asleep" sharply (a wider
  perceptron, or a kind of cell that puts its neighbours to sleep): the user's to decide.
  2e DONE BY HAND, nothing searched: `hand.Index`, a memory of what lies
  where (a wave code + the delta rule), lets the brain find the place from what it sees
  (`--told index`: recall 0.82-0.88 of the world-told figure, holding the same); never told a
  place at all (`--told self --runs`, each new place opened far from the last) it recalls
  0.6-0.8 of the world-told figure and HOLDS x1.3-2.9 as much, because its places are spread
  evenly where the world's were drawn at random. 3b DONE BY HAND (`python -m tissue.grow
  --alone`, `grow.Places`): told nothing, the brain fills the emptiest stretch of its ring and
  gives itself cells when every stretch is in use: x3 in a poor world, x8 in a rich one, level
  with a brain born big there for 0.8 of the cost. WHAT IS STILL BY HAND, and is the work
  ahead: the gate, the index, the latch, the rule of places, the rule of growth. Only the
  cells' rule is found. METHOD: when a search will not find a thing, build it by hand to learn
  what it is worth before asking again; never start a long-lived waiting shell on the desktop
  (the harness reaps it when memory is short), poll the VM in short calls.
  THE AIM RESTATED (the user, 2026-11-12): a brain that thinks, develops and in the end ACTS in
  a simulated world. Turning hand-made parts into cells runs beside the road to a world (forks,
  a choice, a goal), not in front of it; long searches go to the VM unattended. The user wants
  pictures: `python -m tissue.look GENOME.pt --fan 32 --field 24` (one life) and `--thought`.
  STEP 2f (2026-11-12): the gate as a second kind of cell, `Plan.sleep` (a sleep cell
  beside every 8 interneurons feels the place and the eyes, hears no cell, and its word scales
  what its interneurons say and learn). Set by hand it IS the hand gate, but only if it speaks
  WITHIN the tick (`Plan.late`, heard a tick late: recall 109 against 191, holding 9 against 51:
  at every jump the old patch learns a false link). SEARCHED (done 2026-11-12, records
  `runs/tissue/sleep/`): with the hand gate as a scaffold taken away, two lineages of five (za-s1,
  za-s4) find a SHARP gate of their own that holds to 4096 cells (K90 1221 and 1154, 0.7-0.8 of
  the hand gate's; 330 and 289 items held, more than the hand gate's; far cells 0.06 as loud);
  with no scaffold (zb-*) none of five. The first gate found by a search that is sharp and
  scales; bars W1, W2 missed on the count of lineages.
  EXAM 4, FORKS (`tissue/fork.py`): rooms with several ways out, the body feels the way gone.
  By hand, no search: a dendrite per way (`fork.Dendrites`) and the genomes of 1d walk in the
  dark where the body goes (lineage 0: 422 links at 256 cells with two ways); the body's sense on
  sensory cells does nothing. EXAM 5, A GOAL (`tissue/seek.py`): thinking BY HAND, a copy of the
  brain walks every string of ways in the dark and the first way of the shortest plan is taken:
  a wanted room 1-4 steps away is reached by a shortest road 0.92-1.00 of the time on five
  lineages (not thinking 0.15-0.53). Thinking with NO copy, keeping what thought taught, wears
  the map out (0.40-0.59 at distance 4); with its wires still in thought (`Plan.still`, by
  hand) the brain thinks in its own head as well as a copy.
  EXAM 6, A WORLD (`tissue/world.py`, the user's choice, 2026-11-12): a walled square land of
  rooms, a tree on one room in six, one fruit at a time. The brain is told what the room with
  the fruit looks like and nothing else; no study, nobody leads; with no road in its head it
  takes a way at random, and what it wanders through is what it thinks with (copies walk the
  nearest rooms first on its own wires). 256 cells in 36 rooms: 86-130 meals a life on five
  lineages (a perfect memory with the same will 121, born knowing the land 259, blind 5; numb =
  blind). 100 rooms: 256 cells 10-25, 512 cells 17-73. WHAT BINDS IS THE DEPTH OF A THOUGHT
  (trips of 9+ steps straight 0.07-0.55 at 64 rooms though the map one hop ahead is 0.91-0.97
  right); two guessed cures (`--imagery`, `--mumble`) did nothing or harm in a pilot: look at
  failing thoughts before guessing again. By hand in the world: a dendrite per way, stillness
  in thought, the will (the wanted look told; random with no road), the whole thinking.
  Pictures: `python -m tissue.view GENOME.pt [--film out/tissue/world.gif]`. Exam trap: a will
  that remembers where it ate made knowing less pay (a brain with two trees side by side beat
  the oracle); a yardstick with perfect memory is not a ceiling when wandering teaches.
  STEP 6b (2026-11-13): `world --why` showed a long thought fails only at my limit of 256
  rooms a thought (`--budget`); with 4096 the exam at side 8 gives 163/69/123/51/62 meals
  (6a: 95/55/88/53/36), T1-T3 missed: A THOUGHT THAT ALWAYS FINDS A ROAD LOCKS THE BODY IN
  (it goes to and fro between two rooms on two plans that disagree; 16 lives of 80 stop
  eating). 1024 rooms is the better dial. Open: a body that keeps a plan or does not undo its
  last step. `seeker` yardstick (perfect memory + a way never gone): 172/210/231 at side
  6/8/10. STEP 6c DONE (`--curious 0.7`, by hand: with no road, the way the brain speaks most
  quietly of, in place of the dice): 124/79/99/71/47 meals at side 8, x1.3-1.4 on four
  lineages (C1, C2 met; C3 missed, best 0.59 of `seeker`); with 1024 rooms as well
  173/97/123/71/80, and as many locked lives. STEP 6d (side 10, 512 cells): both dials
  167/92/109/49/71 (6a 73/39/42/19/17), 1024 rooms alone as much; L2, L3 met, L1 missed.
  STEP 6e (2026-11-16), A ROAD KEPT (`--keep`, by hand: a road thought of is walked, no new
  thought, while every room is as a copy said): side 8, 4096 rooms, 241/212/214/193/160 meals
  (6b 163/69/123/51/62), no locked life, K1-K4 met; three lineages at or above `seeker` (210).
  `perfect` is beaten because it never goes a way it has not gone once it has a road; the
  brain's false roads, walked, go through every open way of the land (its mistakes explore).
  STEP 6f (side 10, road kept, 4096 rooms): 256 cells 238/173/223/151/99, 512 cells
  301/267/289/224/193 meals (perfect 141, seeker 231): growth pays on every lineage; G1, G4
  met, G2 missed by a hair; 1024 cells 324/290/308/253/234 (G3 missed: x1.06-1.21 over 512).
  BREADTH 1-3 (2026-11-16/17, `docs/tissue-design.md` "Breadth"): in a maze the brain eats
  2.4-4.9x a perfect memory, in an open land about as much; one bit of slack in the match undoes
  the road kept (70/80 lives locked); 21 trees: above both perfect memories. A KNEE: growth pays
  x1.3-2.4 a doubling while cells < the land's ways, x1.04-1.21 after (sides 8 and 10; breadth 4
  asks sides 6 and 12). A land that changes at half-life: a quarter of walls moved is taken as
  well as a perfect memory does, half is not (0.37-0.55 of the last third): the brain unlearns
  slowly; no forgetting was ever asked of the rule. Breadth 4: the knee holds at sides 6 and 12
  (flattens at about 1-2 cells per way; side 12: 512 over 256 cells x2.2-5.8 on all five);
  curiosity adds 4-7% to a road kept. Breadth 5 in part (B13, side 12 at 1024 cells, was still
  running on the VM on 2026-11-17 at 21:00: `out/jobs/b13-*`, collect it): more cells do not
  unlearn faster (0.35-0.49 at 512 cells); right after the change the brain eats an eighth of
  what it did and climbs back no faster than a newborn learns (the control, wires emptied at
  the change, was not run); a maze does not move the knee as far as 16 lives can tell. METHOD:
  lives in a maze eat or starve, so look at the spread over lives before setting a bar on a
  ratio, and compare sizes life by life. READ FIRST for the
  world line: "Where the world line stands" at the end of `docs/tissue-design.md`; the data:
  `python -m tissue.ledger` -> `runs/tissue/world-ledger.csv`; VM queues: `infra/dev/queue.sh`.
  BREADTH from 2026-11-16 (the user's word):
  many ideas, comparable records, for a later reading by a stronger model; record names carry
  a non-default land (`.walls0.5`) and a size other than 256 (`.m512`).
  STEP 4b (`Plan.body`, `tissue.train --arm fork`, six minutes a search): body cells read on a
  dendrite of the cell's own. One lineage of five finds a use for it, a quarter of the
  hand-made dendrites and one hop deep (`runs/tissue/body/`); the dendrite per way stays by
  hand. Cheap to ask again: many starts, lives that pay for depth.
  AFTER THE BREADTH (2026-11-17, the user's word on my proposal; note: "After the breadth"): the
  order is (1) WANTING TO KNOW, (2) FORGETTING beside it on the VM, (3) a thought as a wave in
  the tissue, later. Why: a grown brain in an unchanging land eats 0.85-0.91 of one born knowing
  it; the gap is the first third of a life. STEP 6g DONE: yardstick `explorer` (a perfect
  memory that with no road goes to the nearest way never gone) eats 0.81-0.89 of born-knowing
  in every unchanging land (side 8: 312, side 12: 517, the maze: 228); it is THE YARDSTICK from
  here on ("the brain beats a perfect memory" held only against memories that do not seek).
  Forgetting by yardsticks: a table never doubts a wall, so after shift 0.5 the explorer's last
  third is 60 of 115, and born again at the change (`--reborn`) it eats twice as much; `doubter`
  (`--yardsticks --doubt T`, forgets a way not gone for T ticks) gets 105 at T 640. So a
  changing land asks for slow forgetting IN a body that seeks: roads 1 and 2 are one.
  STEP 6h DONE (2026-11-18): `--explore 0.4` (by hand: a thought with no road leads to the
  nearest way a copy speaks quietly of) makes the brain get about its land nearly as fast as
  the explorer (0.71-0.79 of the ways by an eighth of a life against 0.82) and is worth x1.09-
  1.16 at side 8, x1.07-1.17 at side 12 (bar missed) and x1.5-2.2 in the maze, where the last
  lock is gone; no dial between Q 0.3 and 0.5. It eats half of the explorer's first third:
  THE BINDING THING NOW IS HOW MANY WALKS WRITE A WAY (`python -m tissue.unlearn`: gone once a
  way is said right 0.37-0.61, twice 0.80-0.93; undoing takes 3-4 walks, one more than
  writing). B13: side 12, 1024 over 512 cells x1.07-1.37 (the knee is softer in a bigger land).
  The brain born again at the change eats as much after it as one that kept its wires (the
  old map: a start, then a weight). `doubter` at T 640 costs 1% where nothing changes and
  takes shift 0.5 at 105 of 115 in the last third; T 320 is worse than no doubt.
  STEP 6i DONE (2026-11-19): ONE WALK WRITES A WAY, found by the search when asked. New search
  arm `tissue.train --arm walk` (the stream brain in a world of forks with the hand-made
  dendrite per way, 1-3 laps a life, 4000 steps from each lineage genome): genomes
  `runs/tissue/walk/walk-s0..4.pt`, THE BEST GENOMES FOR A LAND NOW. Gone once a way is said
  right 0.80-0.93 (was 0.37-0.61), one walk undoes a way too, two laps hold MORE (x1.1-1.3, four
  hops deep x1.3-1.7). With `--keep --explore 0.4`, 4096 rooms: side 8, 256 cells 311 / 295 /
  302 / 264 / 272 meals (6h: 264 / 236 / 245 / 224 / 178; `explorer` 312, born knowing 380);
  side 12, 512 cells 441 / 406 / 428 / 333 / 356 (6h 356 / 297 / 321 / 224 / 174; explorer
  517); all 160 lives eat more; W1-W5 met. The last third at side 8 is at the explorer's or
  above on four lineages (it stops seeking once it has a road to every tree). What is left is
  the first third (0.75-0.80 of the explorer's at side 8, half at side 12). My "asked first"
  prediction was wrong: the lineage genomes hold half with one lap, not a quarter (exam 4
  counts bits, a land asks for a whole room). NOT SETTLED: the walk arm is also the first
  search that lived with the dendrites, so a control (`--laps 2 3`) and the old exam (the
  stream) are step 6j.
  STEP 6j DONE (2026-11-19, evening): THE CONTROL UNDID MY ACCOUNT OF 6i. `twice-s0..4.pt`
  (`runs/tissue/walk/`: the same search, two or three laps and never one) write a way in one
  walk as well (0.90-0.94), undo one better (0.95-0.99), and eat 305 / 309 / 307 / 292 / 310 at
  side 8 with a last third of 125 on ALL five lineages (born knowing 127): the gain came from
  searching the rule WITH THE DENDRITES it lives with, not from a link shown once. THE CONTROL
  GENOMES ARE THE BEST IN A LAND AND ARE CARRIED ON. METHOD: a part added by hand changes what
  the rule should be; search again with it in place. Walk genomes elsewhere: no seeking 242-279
  (seeking worth only x1.05-1.12 now), the maze 152-205 (explorer 228), side 8 at 128 / 512
  cells 199-255 / 285-323, side 12 at 256 / 1024 cells 140-306 / 388-487 (explorer 517): the
  knee as before. In the stream (no body) the new genomes lose the dark walk and hold x2-3 in
  thought. IN A LAND THAT CHANGES THE BRAIN IS NOW A TABLE THAT NEVER DOUBTS: shift 0.5, 158-204
  a life (explorer 213, `doubter` T 640 275), 71-81 meals in the half-life after the change
  against 135. That is the largest gap left.
  FORGETTING, STEP 5 DONE (2026-11-20): DOUBT BY HAND WORKS. Three hand-made parts, each
  with its off-switch: `--fade 0.0003` (wires fade slowly), the line `--explore 0.6`, and
  `--sure` (`Mind.sure`: what a copy says under the line is no road and no copy goes on from
  it). The setting was picked on other lands by a rule written before the pilot was read; on
  the exam's lands (`twice-s0..4`, 16 lives) with half the walls moved it eats 111 / 121 / 117 /
  104 / 111 in the half-life after the change (the base 72-91, `explorer` 72, `doubter` 135),
  225 / 240 / 235 / 205 / 233 a life (275), no life locked, each part needed, back at the
  doubter's rate 800 ticks after the change; D1, D3, D4 met. It costs 5-6% where nothing
  changes (288 / 291 / 293 / 276 / 294 against 305-310; D2 missed by a hair) and is level at a
  quarter moved (D5). The line at 0.7 is too greedy; fading at 0.001 far too fast.
  STEPS 6k, 6l DONE: the control genomes are alike in every land (the maze 180-195, side 12
  with 512 / 1024 cells 392-443 / 430-479, explorer 517) and lose the dark walk of the stream
  as the walk genomes do (it is the dendrite). The knee: side 8 x1.14-1.24 then x1.03-1.04,
  side 12 x1.30-1.73 then x1.08-1.10. `long-s0..4` (8000 steps more) eat 0-8% more: the best
  genomes by a little; `twice` stays the base (the doubt records are on it). `fresh-s0..4`
  (random starts, no lineage): all five live in a land (258-303 at side 8): the lineage is a
  head start, not a need. METHOD kept: when a pilot must be read while nobody is there, write
  the rule that picks beforehand and run the exam for everything the rule can pick.
  FORGETTING, STEP 6 FAILED (2026-11-21): the rule searched with doubt's parts in place
  (`tissue.train --arm walk --fade 0.3 --wander 1 2 --hazard 0.3`, new `fork.Walk.wander` and
  `hazard`, new look `python -m tissue.stale`; genomes `doubt-s*`, controls `fade-s*`,
  `change-s*`). It learned a LOW VOICE FOR EVERYTHING, not doubt of what is old (the error
  fell as asked: S1 by the letter), and in a land three lineages of five eat a quarter to a
  half less than the control genomes (`doubt` base 314 / 307 / 190 / 218 / 124; S2-S4 missed).
  Why: an error that punishes a loud wrong word where anything may be wrong teaches quietness
  (score what the teacher teaches, again); and a rule searched with fast fading leans on it
  (the search's 0.3 a lap against the land's 0.08). DO NOT USE the `doubt`, `fade`, `change`
  genomes; `twice` stays the base. STEP 7 DONE: slower fading (0.0001, 0.0002) buys back
  little of doubt's cost; at side 12 the fading of side 8 costs 12-74% of a life: DOUBT MUST BE
  COUNTED A LAP, NOT A TICK (0.08 a lap; the `doubter` says the same: T 640 is worse than no
  doubt at side 12, T 1440 right). STEP 6' (the search asked again with the land's own kind of
  change, `fork.Walk.burst`, and fading) was NOT RUN, decided by a count: the error pulls the
  whole voice down to a third long before the 7% by which age moves it in a search's short
  life can earn anything. THE THREE PARTS OF DOUBT STAY BY HAND.
  A THOUGHT AS A WAVE, THE THIRD ROAD, BEGUN (2026-11-21; note: "A thought as a wave"). A look
  by hand (scratch `wave.py`, on the VM as `out/tissue.wave.py`, not yet a module): a thought as FOUR
  states, one per first way, each stepped by all four ways at once and averaged: a
  superposition of rooms. One life at 256 cells: a room has one code seen or thought of (0.99);
  one state holds 8-16 rooms tellably; a wave finds the first way 1-3 steps away (1.00 / 0.9 /
  0.65) and dies by depth 5-6 whether or not it is kept a front (`--refract`): stepping a mix
  loses it, not the number of rooms.
  WAVE STEP 1 IN FULL (2026-11-22): ONE STATE HOLDS ABOUT 16 ROOMS AT ANY SIZE (256, 512, 1024
  cells alike): a room's code is its look, 12 bits, spread over the cells, the wall of rung 2
  again. A wave kept clear of where it has been gives the first way 3 steps out on 0.8, 4 steps
  0.5-0.75. WAVE STEP 2, a life on waves (`--wave LINE`, `Mind.ripple`): FAILS, 0.5-7 meals a
  life (reach too short, or the body passed to and fro). FORGETTING STEP 8 DONE: doubt counted
  a lap (0.08) works at side 12 (0.90-1.00 where nothing changes, x1.4-1.8 after a change); a
  maze that changes: x1.5-4.0 but a quarter of the doubter's.
  WAVE STEP 3 DONE (2026-11-22, evening): A LIFE CAN BE LIVED ON DREAMS. `--dreams K`
  (`Mind.dream`, by hand): K walks in the dark by ways at random, `--depth` steps, the soonest
  to come upon the wanted look gives its way and its road; no list of rooms, no copy per
  room. The rule picked 1024 dreams of 32 steps with seeking: 208 / 212 / 212 / 192 / 219 meals
  (0.66-0.71 of the life on copies), no life locked, R1-R3 met on all five lineages; 64 / 256 /
  1024 dreams a dial (0.39-0.45 / 0.54-0.58 / 0.66-0.71). A dream's reach is bought with WALKS,
  not cells (1024 cells dream no farther than 256). A look (scratch `dreamwhy.py`, on the VM
  `out/tissue.dreamwhy.py`) says where it loses: roads 1.3-1.9 times the shortest (1.05-1.10
  with loops cut); false roads in a young brain (0.39 of the first third's ticks); false leads
  late (a walk's voice sunk in the dark).
  WAVE STEP 4 DONE (2026-11-23): DREAMS MENDED COME WITHIN A TENTH OF COPIES. Three parts by
  hand, each pays on all five lineages: `--cut` (the road's loops cut), `--again` (the brain
  dreams on with a road in hand, a shorter road takes its place), `--sure` whole for dreams (a
  walk that speaks quietly ends, a new one begins). The rule picked the line at 0.5: 256
  dreams 282 / 291 / 288 / 264 / 291 meals (0.90-0.94 of the life on copies), no life locked,
  M1-M6 met; 64 dreams mended 0.82-0.88 (more than 1024 as they were, my prediction wrong);
  1024 dreams with the line at 0.6: 0.93-0.99 (at 0.5 three lives of 40 lock: THE LINE WANTS TO
  RISE WITH THE NUMBER OF DREAMS). Dear: 1 500-20 000 hops of thought a tick. Records count
  `hops`. Picture of step 3: `out/tissue/dreams.png` (scratch `dreams_png.py`, PIL).
  WAVE STEP 5 DONE (2026-11-25), breadth of mended dreams: N1 met on all five (in a land
  that changes, 256 dreams eat as copies with doubt do, and WITHOUT fading of wires as well:
  dreams give another road each time). Side 12, 512 cells: 0.65-0.80 of copies; the maze
  0.56-0.71 (my guess 0.8-0.95 wrong): a dream loses on FAR TRIPS (9+ steps: straight on
  0.4-0.5, copies 0.95), a walk's reach again. Copies cost 900-1 200 hops a tick (guessed
  150-400), so 64 dreams mended are 1.5 times as dear, 256 dreams 5 times. The knee of size
  as with copies. MISHAP: `vm.sh push` unpacks committed records over what a run on the VM
  has just rewritten; pull before pushing (the base records hold no `hops`: they are in the
  VM's logs `out/jobs/w5-copies-hops-*`).
  THE USER'S HOPE, SAID 2026-11-23: a bigger brain with more power and the right conditions of
  growth should organise itself and do more. What the data says so far: size buys memory,
  never a new ability. GROWTH, STEP 1 DONE (2026-11-25; note: "A brain that grows in its
  land"): `Grown.more` grows a brain wired from every cell (old wires made louder, by hand;
  `--unscaled` off); `--grow SIZE --at SHARE` the examiner's clock; `--grows SHARE --most N
  [--pace 4]`, BY HAND: the brain counts its SURPRISE (what it said it would see by the way
  it went against what it sees; recorded in every life) and gives itself as many cells again
  when surprised too often. The rule picked (share 0.3, pace 2). H1-H4 MET on all five
  lineages at sides 8 and 12: born with 64 cells it ends as one born big (last third
  0.97-1.02), eats 271 / 278 / 276 / 257 / 274 at side 8 (left at 64: 58-89; born 256:
  292-310) and 370 / 385 / 381 / 328 / 389 at side 12 (left at 64: 9-11; born 512: 392-443),
  no life locked; it ends at 256 cells in the land of 256 ways and at 512-1024 in the land
  of 576. LIMITS: surprise cannot tell a land not yet learnt from a brain too small (pace 4
  stops at 512 at side 12, pace 2 goes to 1024); it buys nothing a brain born big lacks; it
  is not cheaper. Old wires made louder keep a good map (growth at half-life: no dip; unscaled
  a third for two eighths) and hold on to a bad one (64 to 512 cells at side 12: unscaled
  eats 4-9% more). Side 16 (4 lives, two genomes): born 512 / 1024 eat 320-391 / 494-543;
  the grower 398-448; a brain with two ways a cell learns the whole land, only later: UP TO
  TWO WAYS A CELL SIZE BUYS HOW SOON A LAND IS LEARNT. Scratch: `exam17.py`, `pilot18.py`,
  `exam18.py`, `growlook.py`.
  SENSES THAT ARE NOT CLEAN, STEP 1 DONE (2026-11-26; note: "Senses that are not clean"). New
  dials of the land, off unless asked: `--alike SHARE` (rooms that wear the look of another
  room, `world.twins`; `--anyroom`: the trees' rooms too) and `--noise P` (each bit of the
  look SEEN is wrong on a tick with this chance). A memory that takes a look for a name is
  undone by either, a table (`runs/tissue/world8.alike*.yardsticks.json`, `world8.noise*`) and
  the brain alike: noise 0.005 / 0.02 / 0.05: 0.79-0.82 / 0.32-0.40 / 0.05-0.07 of the clean
  life (explorer 230 / 129 / 32 of 312); 2 / 8 / 16 rooms of 64 alike: 0.76-0.79 / 0.19-0.21 /
  0.05 (a life is ruined or untouched); a tree's room among the twins: most lives lock. Under
  noise far trips are lost (9+ steps straight 0.02-0.04), no life locks. The parts of doubt
  HARM under noise (x0.49-0.70; I guessed a help), do nothing with rooms alike; dreams no
  better than copies. With rooms alike no size helps. UNDER NOISE SIZE PAYS AS NOWHERE ELSE:
  128 / 256 / 512 cells eat 34-56 / 95-125 / 148-186 at noise 0.02 (x2.2-3.1, then x1.28-1.47 a
  doubling; clean x1.03). WAVE STEP 6 DONE: walks of 64 steps reach farther (the maze
  0.72-0.88 of copies from 0.56-0.71, side 12 0.86-0.88, hops x1.3-1.4); four times the walks
  buy less at three times the price.
  SENSES, STEPS 2 AND 3 DONE (2026-11-27). STEP 2, size under noise: at noise 0.02, 128 / 256 /
  512 / 1024 cells eat 0.15-0.26 / 0.33-0.43 / 0.47-0.56 / 0.54-0.64 of the clean life, flat by
  2048 cells (two genomes); at 0.05 still x1.4-1.7 a doubling at 1024; at 0.005 flat at 0.9 by
  512. Size never buys the far trip. The brain that gives itself cells goes to its cap there
  and eats 0.60-0.68 of the one born big. STEP 3, `--trust REACH` (`world.Trust`, BY HAND, in
  the tables and the brain): the body counts how often it has seen each look; a look within
  REACH bits of the one it said it would see by the way it went is taken for that one, if
  that one was seen more often. The rule picked reach 1. T1-T4 MET: noise 0.02, 203 / 223 /
  208 / 185 / 206 (x1.8-1.95; 0.63-0.72 of the clean life; last third 0.72-0.81; far trips
  straight 0.44-0.55 from 0.02-0.04; no life locked); clean land 0.92-0.99. T5 MISSED: in a
  land that changes 0.84-1.10 of the brain without it (three lineages of five): WITH 12 BITS
  TO A LOOK ROOMS LIE A BIT OR TWO APART and trust makes twins of them. Noise 0.05 wants
  reach 2 (x3-4.9). Size and trust add up (512 cells: 240-272). With trust the grower stops
  at 512 cells in all lives. A memory of looks alone FAILED as a ceiling at 12 bits.
  THE USER'S TARGET, SAID 2026-11-27: a brain put into the REAL world, on an ESP32 at 100 Hz
  ticks with the largest brain that fits, or on an L4 card with an ESP32 as the link.
  SENSES, STEP 4 DONE (2026-11-29), A WIDER EYE: `--eye BITS` (`world.wide`): the same land's
  rooms given looks of BITS bits, the brain grown with as many sensory and output cells,
  NOTHING SEARCHED AGAIN. Clean: 24 / 48 bits eat x1.03-1.04 / x1.01-1.03 the life with 12.
  Trust at 48 bits costs NOTHING, to the meal (clean and in a land that changes: T5's miss
  was the crowded 12-bit code). Noise 0.02 a bit: 48 bits, no trust 44-60, trust 4 196-211
  (0.62-0.65 of clean, last third 0.90-0.93), 512 cells 273-291; 24 bits with trust 3
  253-271 (0.80-0.83: the best noisy life; guessed 0.5-0.6). TRUST NEEDS A FOOTHOLD: 48 bits
  at noise 0.05 a bit (0.91 of the looks wrong) 10-14 meals, 128 cells at 0.02 16-18: the
  brain's word never comes right, nothing is mended; a cliff, not a slope (both guesses
  wrong). A thought costs 2 000-2 500 hops a tick with a wide eye, 6 000-13 000 under noise.
  STEP 4b RUNNING ON THE VM, NOT COLLECTED (2026-11-29): queue `out/jobs23.txt`, log
  `out/jobs/queue23.log`, jobs `s4b-*` (1024 cells, noise 0.03, noise 0.05 at 512 / 1024
  cells, 24 bits at 128 / 512 cells and at noise 0.05); guesses in the note ("Senses, step
  4b"). Scratch: `exam22.py`, `jobs23.py`.
  FORGETTING BY HAND, a pilot only: `Plan.fade` / `--fade F` (wires lose a share of themselves
  on every tick seen; off unless asked) makes the brain WRONG about a way before it makes it
  quiet (one life: 234 meals to 163 at 0.001). Fading alone is not doubt; doubt needs the cell
  to speak quietly of what it is no longer sure of. No exam run on it.
  The desktop also runs other jobs of the user's: NOTHING
  heavy and nothing that waits there (the harness stopped four background commands for low
  memory on 2026-11-17); a 256-cell life is 40 s there and 4 min on the loaded VM.
  The table in the design note says where the ladder stands.
  Commits go to branch `tissue`. The lines below are the OLD plan, kept as history.
- Next: a smarter model setting direction over DeepSeek's cheap mutations;
  environment-coupled worlds. Preferred framing (user's, 2026-07-16): the cell
  grid is a *brain* that self-organizes and drives an external world through
  emitted SIGNALS — e.g. cell clustering in a region raises a "move" signal read
  back as a game action (Snake direction) — rather than the world merely feeding
  read-only channels in. Data flows both ways via physical channels
  (temperature/energy); game ticks can be rare relative to physics ticks. Boxes-
  you-can-push style direct interaction was considered and set aside — cells are
  too simple to manipulate objects; signalling/organizing is the right level.
  Render plan (user's): a SPLIT GIF — life field on the left, the game (snake) on
  the right styled to match the life field, progress strip below; aggregate cells
  for the life render once populations grow. "Learning to play" is a step beyond
  mere coupling: needs selection (fitness = game score) over the argmax8
  inheritance primitives (Exp 3-4 evolution with an external reward). Phase A =
  build the world<->game coupling loop; phase B = add that selection.
- Deployment intent: runs are pure CLI -> trivially parallel as k8s Jobs on the
  user's cluster later; GPU only if we move to Lenia-style continuous physics.
