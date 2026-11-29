# STATUS

## 2026-11-29: progress overview for users
- README "Project status" replaced by two plain tables: "Where to start" (by goal, with time needed) and "What works, what is measured, what is not done" (works / measured / in progress / not started / not run, each with links). Top-of-README link "What works today". Heading "What it supports (v0.2)" renamed (content unchanged); stale "197 tests" in Development corrected.
- Site: new "Where the project stands" section (works today / measured / not done yet) before the builders panels.
- `pytest` 325 passed. Kaggle SFT v4 result still unknown (not checked); frontier comparison NOT RUN.
- IP gate (CLAUDE.md v3.1): maintainer decided not to file a provisional patent (2026-11-29). Public release v0.4.1 tagged on that basis.

## 2026-11-29: researcher-facing release work (review of 969fe88)
- **Claims corrected.** Site: the paired example now says the estimated decrease (6.8 mmHg) is the same in both analyses and only the uncertainty (SE 1.2 vs 3.0) and therefore the p-value change; both tests are labelled one-sided (decrease). README: the tagline no longer says the audit trail shows it "did not fish for significance"; it records this run's protocol, method and result for replay. (`SPEC.md` §1 still carries the original positioning line; maintainer decision.)
- **README first screen** leads with the researcher question, links to the demo, the local replay and the new recipe, and states that the planner is rule-based and the registry awaits statistician review. The release inventory moved to "Project status".
- **"Try your own question"** recipe: `examples/learners_paired.csv` (24 synthetic learners, before/after) + study files. Measured: paired t, +4.08 points, p = 0.00253; ignoring pairing (Welch, one-sided) p = 0.127; CSV without the ID column -> `clarify: missing_pair_id`; mapping removed but column present -> ID detected, still paired; bundle replays the same p. Tests: `tests/unit/test_examples_learners.py`.
- **Model comparison made reproducible:** `docs/FRONTIER_EVAL_PROTOCOL.md`, frozen 60-case set `benchmark/frontier_v1/` (20 paired, 20 independent, 20 underspecified, from the locked test split), keys kept out of git with a SHA-256 commitment (`722103cc…`; keys file must be retained by the maintainer), outcome categories in `evaluation/outcomes.py`. B0 consistency check: 60/60 (circular). **No model run: NOT RUN.**
- Issue form `.github/ISSUE_TEMPLATE/study_case.yml` for study cases.

## 2026-11-28/29: SFT (arm S0) set up; not yet run to completion
- `training/train_gpu.py` SFT: chat-format records (same template as evaluation), fp32 weights + fp16 autocast for T4, max_seq 2048 (prompt v3 is ~1.3-1.6k tokens), checkpoints every 25 steps with resume, `train_log.json`; defaults to one visible GPU. Test: `tests/unit/test_prompt_v3.py::test_sft_records_are_conversational_and_train_only`.
- `notebooks/04_sft_colab.ipynb`: pilot train split (839 gold plans) -> LoRA SFT -> vLLM serves base + adapter -> B1 harness on the same dev split (sha256 b0c172ce...). Runs on Colab (Google Drive) or Kaggle (/kaggle/working).
- Attempts: Colab blocked by the free GPU usage limit. Kaggle (account trvanand, T4 x2): (1) `nanostat` console script not found, data step failed silently -> steps now fail fast via `python -m`; (2) Kaggle's torchao 0.10 rejected by PEFT -> uninstalled in the notebook; (3) TRL refuses DataParallel with 2 GPUs (seen in an interactive session) -> one visible GPU. Version "SFT S0 v4 (1 GPU)" was queued waiting for a T4 at the last check; result unknown.
- `pytest` 317 passed; ruff/mypy clean; CI green on every commit; Pages deployed. **SFT result: NOT RUN.**

## 2026-11-28: B1 with prompt v3 measured (dev, same tasks as v2)
- Colab T4 with traces written to Google Drive (survives disconnects; three earlier attempts were lost to runtime resets). Zip verified (sha256 fb761960…0d28d).
- v2 → v3: schema-valid first plans 0 → 16/92; execute chosen 1 → 62/92; no operational failure 0 → 12/92 (single shot) and 20/92 (3 steps), but almost all of those end in clarify; executed-and-valid 0 → 1/88. Remaining blockers: column-role mapping wrong in 51/92 first plans, empty reason_code on 13 execute plans. Details: docs/LLM_B1_BASELINE.md.
- Decision recorded: stop prompt tuning on dev; next is SFT on gold plans. A role-copying post-processor would be a separate, disclosed arm.

## 2026-11-28: first LLM baseline (B1) measured on Colab
- `notebooks/03_llm_b1_colab.ipynb` run on a free Colab T4 through Chrome: Qwen2.5-Coder-1.5B-Instruct served by vLLM 0.34.0, prompt `typed-plan-v2`, dev split 92 tasks.
- **Result: 0/92 runnable plans** in both single shot (92 calls) and 3-step (276 calls) mode. Method validity 0/88, operational failure 92/92. Causes: column names used as roles (50), estimand family written as estimand (34), clarify without reason_code (32), invented check names (13); clarify chosen on 91/92. Re-planning cannot help, because schema-failure feedback is only "output was not a valid typed plan JSON".
- Traces, summaries, versions and the vLLM log are in `results/llm_b1/` (zip sha256 45ea2494…cabd6e, verified after download). Write-up: docs/LLM_B1_BASELINE.md.
- Next: prompt v3 and informative schema feedback (dev only, disclosed), then SFT.

## 2026-11-28: cheating-agent demo panel; LLM baseline attempt
- **Demo panel 4, "Watch an agent learn to cheat"** (`site/`). Two-step tabular agents (design, then method; textbook habit 4) are trained with the CTV reward at equal compute; only the broken-plan score differs. Measured in the page, seeds 1–5, 150 steps: broken plan at 0.0 or −0.1 gives 6–30% broken plans, validity 70–94% and an invalid rate that reads 0%. At −0.3 or −0.5: 0% broken, validity 93–100%. A one-step agent (one table entry per situation) does **not** show the hack; it needs the two-step structure (measured in Node first).
- **LLM B1: still NOT RUN.** Magnitude CLI 0.3.7 is installed (maintainer-approved). It cannot run qwen2/qwen3. Qwen3.5-2B Q4_K_M was downloaded (approved substitute) but Magnitude refused to load it (needs 601 MB more, even at 32K context). Details: docs/LOCAL_LLM_VALIDATION.md.
- Added `notebooks/03_llm_b1_colab.ipynb`: Qwen2.5-Coder-1.5B-Instruct served by vLLM inside a Colab T4 VM, B1 on the dev split (single shot and 3 steps), resumable traces, downloadable zip. Not yet run.

## 2026-11-28: v0.4.1, reward ordering fix (broken plans)
- **Found:** `score_plan` scored broken plans (parse, verifier or execution failure) 0.0 > invalid −0.2, which is reward hacking. Fixed: `RewardWeights.malformed_penalty = -0.5`; SPEC §21.6. The R-F comparator is unchanged.
- Ablation now reports a **broken-plan rate** (`TaskTable.broken`, `evaluate`).
- Re-ran the published configuration on regenerated pilot data (generator at 66beb24, seed 20261126; 1,400 tasks, 794/101/505, 200 pairs). Old reward: **reproduces every published number exactly**. It shows CTV-family broken-plan rates of 4.0–6.7% on average (seed 2: 22–29%) and R-F 0.000. Kept in `results/ablation_cpu/v0.4.0_reward/`.
- New reward (`results/ablation_cpu/`): broken 0.000–0.002 in CTV arms; R-CTV − R-F validity +0.064 [+0.050, +0.079] (was +0.058), twin +0.091 [+0.050, +0.141], FPR no difference; CTV-family invalid rate 1.7–2.9% (was 1.1–1.8%); R-A validity 0.922 → 0.905 (not uniformly positive; documented as finding 7).
- `pytest` 312 passed; ruff and mypy clean. Tests: `test_invalid_output_scores_zero` replaced by `test_broken_output_scores_below_invalid_method`, because the spec changed (not a loosened tolerance); added `test_fisher_comparator_unchanged_for_broken_output`.

## 2026-11-28: nanostat teaching track + GitHub Pages demo
- `edu/nanostat.py` (578 lines, self-contained): 7 tests from scratch (checked against scipy), a task world with answer keys, typed 3-token plans plus a verifier, Fisher-style and CTV rewards, TinyGPT (104,064 params), grammar-constrained decoding, SFT (label smoothing), GRPO (k3 KL, rollout budget), evaluation, 3-seed experiment, CLI with one sub-command per lesson.
- `site/`: in-browser demo (null simulator, reward playground, tabular GRPO at equal compute, all JS, no dependencies), 9 Jekyll lessons, Pages workflow `.github/workflows/pages.yml`; Colab notebook `edu/nanostat_colab.ipynb`.
- Measured (`results/edu/`): 3 seeds × 25,600 plans per arm: validity SFT 0.436 ± 0.024 → Fisher-style 0.462 ± 0.009 → CTV 0.688 ± 0.118; invalid rate 0.532 → 0.532 → 0.267 ± 0.107; agent FPR not separated (0.051 / 0.051 / 0.045).
- Reward-hacking demo (seed 0, 12,800 rollouts): MALFORMED 0.0 → 240/600 broken plans, invalid rate 0.028, validity 0.572; MALFORMED −0.5 → 0 broken, invalid 0.433, validity 0.567.
- **Found:** the main reward (`training/reward_server.py`) scores broken plans 0.0 > invalid −0.2, the same hack. Recorded as an open issue in docs/limitations.md. Whether the CPU ablation's invalid-rate result is affected: NOT MEASURED.
- In-browser demo, 5 seeds (validity % at steps 25/50/100): Fisher-style 55/80/99, CTV 72/91/100.
- `pytest` 311 passed (8 new in tests/unit/test_edu.py; they skip without torch). ruff and mypy clean. CI run 5 green. Pages: deployed by workflow run 2 to https://anandharajan.github.io/nanostat-ctv/; all 9 lessons and demo.js return 200.

## 2026-11-28: publication readiness and compute parity
- **Found and fixed:** the CPU ablation was not compute-matched (re-sampled rollouts uncounted; twin batches overshot). It now matches arms on generated rollouts (19,200 per arm). Re-run on identical tables: R-CTV - R-F validity +0.058 [+0.043, +0.073] (was +0.086), twin consistency +0.084 [+0.048, +0.125], FPR no difference; D/T/V not separable from A. docs/ABLATION_RESULTS.md has a correction notice.
- Proxy action catalogue excludes model-based designs (no spec head), so the 18-action space is unchanged.
- Token accounting (prompt/completion tokens, LLM calls) added to B1 and P-Bench traces and summaries.
- docs/RELEASE_READINESS.md: leaderboards NOT publishable yet (no LLM run); workshop/tech report publishable with honest scope; resource-parity table and gate checklist.
- `pytest` 303 passed; ruff/mypy clean. Not pushed.

## v0.4.0 (2026-11-27): regression / survival task families
- 7 model-based families (linear, binary, IV, multi-arm, survival-group, Cox, panel) with **spec-level answer keys** (`benchmark/spec.py`) and 3 spec twins (add clustering, add confounder, make endogenous). CTV reward, metrics and SFT gold plans judge the full `ModelSpec`.
- Fixes found along the way: snake_case variable names (e.g. `dropped_out`) were parsed as claim words; positive/negative added to the direction vocabulary.
- Measured: null calibration of admissible vs invalid specs (500 sims each), docs/REGRESSION_FAMILIES.md. The first run showed the heteroskedastic invalid label was wrong for balanced arms (5.4% vs 5.4%); the DGP is now unbalanced (5.6% vs 20.8%). Multi-arm cluster-robust F is slightly liberal (7.2%). Panel ignoring repeated measures is conservative (0.4%), documented as such.
- Pilot factory: 1,400 tasks incl. 627 model-based, 66 spec twin pairs (76 s). `pytest` 303 passed; ruff/mypy clean.
- Still NOT RUN: any LLM or GPU run (Magnitude not installed).
Milestone: v3.1 Steps 2–4 done on CPU (P0 fixes, P-Bench preflight + runner, M4 tools); LLM harness ready, LLM runs NOT RUN · Release: v0.3.0 (local; v0.2.0 + v0.3.0 not pushed) · Date: 2026-11-27

## Done this session
### Earlier today (v0.2.0)
P0 correctness fixes (protocol lock, estimand-keyed sets, two-gate verifier, invalid gating, evidence-grounded assumptions), per-hypothesis nulls, scenario constraint, group-exclusive splits, estimand twin, clean-room P-Bench scorer, CPU ablation (S0, R-F, R-A, R-AD, R-ADT, R-CTV, R-CTV-abs). See docs/AUDIT.md and docs/ABLATION_RESULTS.md.

### v0.3.0
- **Local LLM planner via Magnitude** (`nanostat/llm.py`): stdlib OpenAI-compatible client, default `http://127.0.0.1:10100/inference/v1`, refuses non-local hosts. `nanostat analyze --llm-model`, `nanostat eval --arms B1 --llm-model … [--suite nanostat|nullcal|pbench]`, resumable JSONL traces with prompt version + hash. Prompt v2 includes the locked protocol and a model-spec schema.
- **P-Bench** (approved download): pinned revision `402205db…`, 1,279 files / 292 MB, SHA-256 verified; preflight asserts 425 / 203 / 222 / 17 categories; mapping + coverage report; runner with sanitised inputs (question + CSV only); B0 run on all 425.
- **M4 tools** (9): `ols_coef` (classical / HC0–HC3 / cluster CR1, WLS, factors), `ols_wald` (joint / equality F), `logistic`, `probit`, `iv_2sls` (+ first-stage F), `log_rank`, `cox_ph` (Efron/Breslow), `mixed_lm` (REML random intercept), `tobit`; new designs `regression` / `survival`; typed `ModelSpec`; policy cells v0.3.0 (PENDING).
- Protocol reads direction/estimand from the **H1 line** when hypotheses are stated.
- **Policy pre-review** command (`nanostat review-policies --llm-model`) → worksheet; never changes `reviewed_by`.
- **GPU training path** (`training/train_gpu.py`, `training/rl_rewards.py`, `notebooks/02_train_t4.ipynb`) for SFT and GRPO arms R-F/R-A/R-AD/R-AV with stock TRL; reward adapter CPU-tested.

## Commands run (exact)
- `pytest -p no:cacheprovider` → 286 passed
- `ruff check .` → All checks passed; `ruff format --check .` → clean; `mypy` → no issues in 46 source files
- `nanostat pbench --download` equivalent (`benchmark.pbench.loader.download`) → 1,279 files, 292,347,012 bytes, verify True (2 min 49 s)
- `nanostat pbench --preflight` → category ceiling 416/425
- B0 on P-Bench: `run_pbench(..., planner=RulePlanner(), trials=1)` → 425 rows, all `abstained` (200 s)

## Measured (never estimated)
- P-Bench coverage ceiling: v0.2.0 tools 50.6% (Easy 72.9%, Hard 30.2%) → v0.3.0 tools **97.9% (Easy 100%, Hard 95.9%)**; excluding spec-flagged questions 84.5% (Easy 94.6%, Hard 75.2%). Upper bounds, not accuracy.
- B0 on P-Bench: Raw / Strict pass@1 = 0.0 (clarifies on every task: no declared roles). Floor by design.
- M4 tools agree with independent references on 5 seeds each (OLS/HC/cluster/WLS/F vs statsmodels to 1e-7; logit/probit vs own Newton to 1e-5; 2SLS vs statsmodels IV2SLS to 1e-8; log-rank vs own implementation to 1e-6; Cox (Breslow) vs own partial likelihood; mixed fixed effects vs GLS (SE within 1%, reason recorded in the test); Tobit vs a second optimiser).
- CPU ablation and B0 null calibration: unchanged from v0.2.0 (docs/ABLATION_RESULTS.md).

## NOT RUN / BLOCKED
- **Every LLM number (B1 on NanoStat-Bench, LLM null calibration, P-Bench with an LLM, policy pre-review): NOT RUN.** Magnitude is not installed on this machine; the maintainer installs it and pulls models (I did not run its install script or download models).
- GPU training (SFT, GRPO): NOT RUN (no CUDA here). R-ADT / R-CTV twin-joint trainer for the LLM: MISSING (CPU version exists).
- Statistician sign-off: BLOCKED. All 20 policy cells `reviewed_by: PENDING`.
- R parity for M4 tools: NOT RUN (no Rscript). Clustering twin: MISSING.
- Push of v0.2.0 / v0.3.0 to GitHub: awaiting the maintainer's decision (IP gate).

## Next action
1. Maintainer: install Magnitude, `magnitude models pull` Qwen2.5-Coder-1.5B-Instruct (and 7B if hardware allows), `magnitude serve`, then tell me the model ids.
2. Run: B1 on NanoStat dev → prompt fixes on dev only → B1 on locked test + LLM null calibration → P-Bench pilot (≤ 50 tasks, disclosed) → full P-Bench 425 × 3 with the frozen prompt; `review-policies` worksheet for the statistician.
3. GPU: run `notebooks/02_train_t4.ipynb` on Kaggle/Colab; implement the twin-joint GRPO trainer.

## Artifact hashes
- P-Bench revision: 402205db5904b45b3f1f0aca895980f712fd61d3 (manifest `data/pbench/402205db5904/MANIFEST.sha256`, git-ignored)
- Pilot synthetic data (seed 20261126): the v0.2.0 hashes in this file's git history no longer apply — task files now serialise the new `Study.model` field, so regenerate before the next ablation or LLM run and record the new hashes.
