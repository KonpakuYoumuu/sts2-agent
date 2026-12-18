# Project plan — Slay the Spire 2 agent with RL + neural networks

## Progress (updated 2026-12-18)

| Phase | Status | Result |
|---|---|---|
| 1. Interface | ✅ Done | STS2MCP mod (patched for the Enchant screen) + Python client; random bot finished 20/20 runs with no hangs |
| 2. Harness & logging | ✅ Done | Every decision logged; headless fast mode + supervisor: **~75 runs/hour** unattended (was ~30 windowed); `--explore` flags random moves |
| 3. Heuristic baseline | 🔄 In progress | 596-run headless batch: median floor 17 (Act 1 boss), 20% beat Act 1, best floor 50 (final boss); no wins yet. **Route planner (Step 1): 54% beat Act 1 vs 22% before** (26-run early result) |
| 4. Imitation learning | ✅ Done (combat) | Transformer combat policy copies the rule-based bot's move 90% of the time and **plays about as well live** (50 vs 50 runs: floor 16.6 vs 16.9, same HP loss within noise); trains in 6 min on the GPU ([04-imitation-learning.md](04-imitation-learning.md)) |
| 5. Combat simulator | 🔄 Fight arena working | Real game headless with the developers' fast switches (~75 runs/h), and now a **fight arena**: any logged fight situation (5,999 scenarios) set up and played directly, ~750 fights/h; boss fights match real outcomes (17/40 vs 17/40) ([05-fight-arena.md](05-fight-arena.md)). First PPO run (2,400 fights): **no improvement** over the imitation network. Run 2 (per-move rewards) **paused at round 91/150**, no improvement so far |
| 4b. AutoSTS2 as teacher | 🔄 Pipeline built, no data yet | Mod ported to game v0.111; AutoSTS2's moves recorded headless at Instant speed with an exact move log (`STS2MCP_MOVE_LOG`); `infer_actions --moves` turns recordings into run logs; `supervise --record` keeps collection unattended (2026-10-05). No collection batch or trained model yet |
| 6–7 | ⏳ Not started | |

Details: [01-interface-research.md](01-interface-research.md) (interface, mod quirks), [02-heuristic-bot.md](02-heuristic-bot.md) (rule-based bot, results, known weaknesses).

## Next steps: learn from AutoSTS2 (agreed 2026-12-18)

[AutoSTS2](https://steamcommunity.com/sharedfiles/filedetails/?id=3805281369) is a Steam Workshop mod that plays full runs by itself. It is glue around other mods: **Combat Solver** (search over the current fight) plays combat, **尖塔军师** (a rule-based advisor) handles events, shops and other nodes, and AutoSTS2 adds its own route and potion rules. The author reports **~40% wins and ~80% reaching the Act 3 boss** (142 runs, random character, Ascension 10, versions 0.1.7–0.1.10) and calls the numbers unreliable. Our rule-based bot has no wins at Ascension 0.

So AutoSTS2 is not a competitor to this project but a much stronger teacher than our rule-based bot, and the bar the neural agent has to clear. A network can improve on it in two places: speed (search per move is slow; a network is one forward pass) and the fixed advisor rules for strategic choices.

| Step | What | Why / done when |
|---|---|---|
| 1. Move to the latest patch | Port STS2MCP from v0.111 to the newest game version (v0.115.0 on 2026-12-18), check AutoSTS2 and its required mods run on it, then run ~5 runs with `supervise --record`. See *Follow the latest patch* below | Recorder finishes runs unattended on the newest version and the move log matches the screens |
| 2. Collect | A few hundred AutoSTS2 runs overnight, at our target setting (one character, Ascension 0) plus some at Ascension 10 to compare with the author's numbers. Log AutoSTS2's own win rate on fixed seeds | AutoSTS2 baseline win rate measured by us; raw data for steps 3–4 |
| 3. Imitate AutoSTS2 in combat | `infer_actions --moves` → `build_dataset` → `train` as `combat_bc_v3`; compare with `combat_bc_v2` and AutoSTS2 on identical arena fights (`compare_bots`) | v3 loses clearly less HP than v2 per fight, closer to Combat Solver |
| 4. Strategy network | Value network predicting run outcome from deck/relics/HP/floor, trained on AutoSTS2 runs (which reach Act 3 and include wins) plus our own runs; also imitate its card/path/shop/event choices | Replaces the rule-based strategic choices; first full-NN runs that win |
| 5. Combat RL from v3 | Resume PPO in the arena from `combat_bc_v3` instead of v2 (both runs from v2 showed no improvement) | The network beats its teacher on arena fights |

Paused: PPO run 2 (from v2, round 91/150) is not resumed; step 5 replaces it.

Extra data: [Spire Codex](https://spire-codex.com/) publishes uploaded human runs through a documented API: a daily bulk export (3.77M runs on 2026-12-17, one file per game version, with deck, relics, map path and card choices) and ~84k move-by-move replays (`/api/runs/{hash}/replay`: draws, intents, plays, hits, decisions with all options shown). Use the per-version export for the strategy network (step 4) and winning replays as a second combat teacher (step 3). Replays are event logs, not state snapshots, so they need a converter to our state format. Respect their terms (documented API only, rate limits) and credit them.

## Follow the latest patch (agreed 2026-12-18)

The agent targets the **newest game version**, not a pinned one. Every patch should be a routine, mostly scripted update rather than a port by hand.

| Piece | What | Done when |
|---|---|---|
| Version check | Read the game version (`release_info.json`) at harness start and store it in every run log and model folder (`build_id`). Refuse to mix versions in one dataset unless asked. Compare with the latest version Spire Codex reports (`/api/versions`, `/api/beta/version`) | Every log line and model says which patch it came from |
| Know what changed | Pull the patch's changes from Spire Codex (`/api/changelogs/{tag}`, `/api/beta/diff`) and list changed cards, relics, monsters and events | A per-patch change list, so we know which data files and fights to re-check |
| Mod update | Keep our STS2MCP changes as small patch files (`patches/`) on top of upstream; on a new version: pull upstream, apply our patches, build, run the unit tests and a 5-run smoke test (`supervise --runs 5`). Keep a short checklist of what broke last time | New patch running unattended within a day, most of it scripted |
| Game data | Regenerate card/encounter data (`agent/data/*.json`) from the game or Spire Codex's `/api/cards`, `/api/monsters`, `/api/encounters` instead of editing by hand | Data files rebuilt by a script for each patch |
| Network inputs | The network uses learned embeddings per card/relic/monster ID: new IDs get a fresh slot in `vocab.json` and fall back to their numeric features (cost, damage, block) until fine-tuned | Old models load and play on the new patch without crashing |
| Retrain | Download that patch's Spire Codex export, collect new AutoSTS2 runs, then fine-tune from the previous patch's model (not from scratch); evaluate on fixed seeds and arena fights per patch | A per-patch result table: win rate, HP lost per fight, vs the previous patch's model |

Dependency risk: AutoSTS2 and its required mods (RitsuLib, Combat Solver, 尖塔军师) also have to update for each patch. Until they do, collect only our own and Spire Codex data for that patch.

## Earlier next steps (agreed 2026-09-27)

Where the bot loses (596 runs): 80% of deaths are in Act 1 (boss 38%, elites 26%, normal fights 16%). The strongest predictor of beating the Act 1 boss is HP on arrival (15% at 40–60% HP, 40–45% above 60%); deck size, basics left and relic count barely differ between wins and losses. So combat play is weak, and HP is spent badly on the way to the boss.

| Step | What | Why |
|---|---|---|
| 1. Route & rest planning ✅ (first result) | Choose map routes and heal/upgrade by an estimated chance of beating the act boss, with HP losses and death risk measured from the logs (early elites are the costliest) | Cheap, measurable; targets HP at the boss |
| 2. Fight arena ✅ | Mod change: start any fight (enemy, deck, HP, relics) directly in the headless game; fixed fight suites for evaluation | Any fight on demand (~750/hour), comparisons on identical fights; prerequisite for RL |
| 3. Combat RL (+ lookahead) | PPO from the imitation weights in the arena; try in-game lookahead for the current turn | The step that can beat the rule-based teacher |
| 4. Strategy network | Value network predicting run progress from deck/relics/HP/floor; overnight runs with randomized strategic choices; the user's recorded wins as examples | Replaces the rule-based card/path/shop/event choices |

## Goal and scope

- **Target:** a neural-network agent that clearly beats a heuristic baseline in win rate, with **one character at Ascension 0**. Expand later. Stretch goal (2026-12-18): match AutoSTS2's win rate at the same setting, then beat it.
- **Metric:** win rate and mean floor reached over ≥200 runs on fixed held-out seeds, plus per-act death causes.
- **Non-goal (for now):** end-to-end RL from scratch on the live game. It's too slow (see *Why hybrid*).

## Why hybrid

| Constraint | Consequence |
|---|---|
| The live game gives roughly hundreds to low thousands of runs/day (to be measured) | Enough for supervised learning, far too little for RL from scratch |
| Wins depend on decisions made 40+ floors earlier | Credit assignment is hard, so split combat (short horizon) from run strategy (long horizon) |
| Legal actions vary every step | Action masking plus set/attention encoders over cards and enemies |
| Early Access patches change numbers | Pin the game version; keep card/enemy data in data files; re-evaluate after updates |

So: **RL where we can simulate cheaply (combat)**, **supervised/offline learning where we can't (run strategy)**, with imitation learning to bootstrap both.

## Architecture

```
 Slay the Spire 2 + STS2MCP mod  (REST, localhost:15526)
              │
      agent/interface   ── state → typed Python objects, action execution, polling, rejection handling
              │
   ┌──────────┴───────────┐
 combat policy         strategy policy
 (PPO, masked;         (win-probability value net:
  trained in sim,       card picks, path, shop, rest, events)
  fine-tuned live)
              │
      harness/  ── batch runs, logging every (state, action, outcome), metrics
              │
      sim/      ── fast Python combat simulator (one character, Act 1 → 3)
```

### Model sketch

- **Encoding:** each card, relic, power and enemy becomes a learned embedding of its ID plus numeric features (cost, upgraded, HP, block, intent damage…). Hand, piles and enemies are sets fed through a small transformer or DeepSets encoder, pooled together with global features (HP, energy, floor, gold).
- **Combat head:** logits over `(card slot × target) + potions + end_turn`, masked to legal actions. A value head for PPO.
- **Strategy value net:** `V(deck, relics, HP, gold, floor, act) → P(win)`. Score each option by the value of the state it leads to.

## Phases

### Phase 1 — Interface ✅
- Build STS2MCP from source (the 0.4.0 release is broken on game v0.107.1; the fix is on `main`). **Pin the game version.**
- `agent/interface`: `get_state()`, `act()`, wait-until-stable polling, retry/rejection handling, re-query after every card play.
- **Milestone:** a random-legal-action bot completes 50 full runs with no hangs.

### Phase 2 — Harness and data logging
- Batch runner with seeds, instant mode and (if possible) several game instances.
- Log every decision as JSONL: `(state, legal_actions, action, run_id, floor)`, plus the final outcome per run.
- Measure throughput (runs/hour), since it sets the training budget.

### Phase 3 — Heuristic baseline
- Greedy combat (block vs. incoming damage, lethal checks, power priority) and tier-list card picks / path rules.
- **Milestone:** baseline A0 win rate on held-out seeds. Everything after this is compared against it.
- Also the data source for imitation learning.

### Phase 4 — Imitation learning
- Gymnasium-style observation/action encoding shared by every later phase.
- Train the combat policy and strategy choices by behavior cloning on heuristic (and own-play) logs.
- **Milestone:** the cloned policy plays about as well as the baseline live.

### Phase 5 — Combat simulator + RL (core RL work)
- `sim/`: deterministic, seedable Python combat engine for one character's card pool and the Act 1 enemies, with card/enemy definitions in data files.
- Validate against the live game by replaying logged fights and diffing the states.
- PPO with action masking (`sb3-contrib` MaskablePPO or CleanRL), initialized from the Phase 4 policy. Reward: `−HP lost`, `+win`, a small penalty per turn.
- Extend to Acts 2–3 enemies.
- **Milestone:** the RL combat policy loses less HP per fight than the baseline, in the simulator and live.

### Phase 6 — Strategy value network
- Train `P(win | run state)` on logged run outcomes (Monte Carlo targets). Retrain as better policies generate better data.
- Use it for card rewards, pathing, shop, rest and events.
- **Milestone:** a full NN agent beats the baseline win rate with statistical significance.

### Phase 7 — Live fine-tuning and expansion (optional)
- Small-step PPO fine-tuning of the combat policy on the live game.
- More characters, higher Ascension.

## Tooling
- Python 3.11+ (3.13 installed), PyTorch, Gymnasium, sb3-contrib or CleanRL, numpy, pydantic (state schemas), TensorBoard or W&B.
- .NET 9 SDK (to build/patch the mod).
- A GPU is optional; simulator speed matters more.

## Risks
| Risk | Mitigation |
|---|---|
| Game updates break the mod | Follow the latest patch on purpose (see *Follow the latest patch*): keep our mod changes as small patch files, script the rebuild and smoke test, record the version in every log |
| The simulator doesn't match the game | Replay-diff tests against logged live fights |
| Live throughput too low | Instant mode, several instances, move more training into the simulator |
| Reward hacking in the simulator | Always evaluate live on held-out seeds |
