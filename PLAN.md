# PLAN — distribution, and how we will know it failed

2026-11-24. Draft. Nothing in this file has been executed: no repo exists publicly, no comment has been
posted, no post has been made.

## The rule this plan exists to enforce

The last artifact of this kind — `doteyeso-ops/rx580-vulkan-agents`, a working RX 580 Vulkan inference build
with before/after numbers (pp512 59.7 → ≈159, tg128 10.6 → ≈16.4 at PL+20), raw CSVs and a demo video — had
**1 star, 0 forks, 3 views (2 unique), 8 clones (8 unique) in 14 days, and exactly one referrer: `github.com`**.
No external link to it has ever existed. It was pushed once and never updated.

The artifact was fine. Distribution was zero. So the unit of success here is not "published", it is
**"linked to from somewhere we do not control"**, and that is a number GitHub will report to us.

**Definition of done:** at least one referrer row in `traffic/popular/referrers` whose `referrer` is not
`github.com`, within 14 days of the first link going live.

---

## Stage 0 — pre-flight (all must pass before any link is posted)

| # | check | how | pass condition | status |
|---|---|---|---|---|
| 0.1 | Repo exists and is public | `gh repo view doteyeso-ops/legacy-fastpath --json isPrivate,url` | `isPrivate=false`, URL resolves in a logged-out browser | open |
| 0.2 | README renders | open the URL in a private window | tables render, no broken relative links, `posts/` and `PLAN.md` present | open |
| 0.3 | Every number in the README traces to the ledger | diff README tables against the raw `llama-bench` logs | zero numbers without a log line behind them | open |
| 0.4 | No implied merge | read README §4 and the comment draft top-to-bottom | "merged" appears only as a negative, or as the name of the **local** branch `merge-q4k-fuse` with "not upstream" in the same sentence; "landed" and "accepted" appear nowhere | open |
| 0.5 | Raw logs committed | `ls ledger/` | the CSVs/logs referenced in README §6 exist, not "would be the first thing to add" | open |
| 0.6 | Date check | `date` | everything says 2026-11-24, nothing says "today" or a relative date | open |
| 0.7 | Baseline traffic snapshot taken *before* first link | see Stage 2, run it now | a zero-referrer baseline file exists, so any later row is provably new | open |
| 0.8 | **Kernel claim gated on an end-to-end measurement** | see "Gate 0.8" below | an end-to-end tok/s figure exists for a build in which the LUT kernel actually dispatches, with a quality statement that is true on the decode path | **SATISFIED 2026-11-24 at `d1d9942`, per-model, with the decode-path PPL comparison** |
| 0.9 | **End-to-end result gated on independent reproduction** | see "Gate 0.9" below | a second machine or a second person reports a delta in the same direction before any link is posted | open |

0.5 is now the weakest point together with 0.9: the README admits the raw logs are not in the repo. Posting
without either makes the thing a claim rather than a receipt, and they are the first two things a hostile reader
will ask for. Fix before posting, or cut the numbers that cannot be backed.

Nothing else is missing any more. The gate/up fusion used to live in an unexported commit; it is `patches/0005`,
and the series is complete at 8 patches.

## Gate 0.8 — SATISFIED, 2026-11-24, at the merged state

**The merged state, which is the current best and the only frame the pack uses:**

| item | value |
|---|---|
| branch / commit | **`merge-q4k-fuse` @ `d1d9942`** (local merge; **not** an upstream merge) |
| series | **8 patches, 2,199 insertions, 2 deletions, 5 files** — `q5k-lut.cu`, `q5k-lut.cuh`, `mmvq.cu`, `mmvq.cuh`, `ggml-cuda.cu` |
| base | llama.cpp `67107ac`; also applies to master `e6443bd` with one argument fix (`quantize_row_q8_1_cuda` signature), where the 1.7B goes 118.94 → 146.16 (**+22.9%**) |
| coverage | dense `Q4_K`, `Q5_K`, `Q6_K`, decode (`ncols_dst == 1`), `ne01 >= 4096`, `cc == 600` |
| kill switches | `GGML_CUDA_NO_SM60_LUT` (master), `_Q4K`, `_Q5K`, `_Q6K`, `GGML_CUDA_NO_SM60_FUSE`, `GGML_CUDA_NO_SM60_LUT_INPLACE` — all `getenv(...) != nullptr` |

**The measurement, `llama-bench -p 512 -n 64 -ngl 99 -r 6`, stock and patched from one binary:**

| model | kind | stock tok/s | patched tok/s | delta | why |
|---|---|---:|---:|---:|---|
| LFM3-1.7B-Q5_K_M | dense Q5_K_M | 118.67 / 118.69 | 145.37 / 145.53 | **+22.5%** | dense Q5_K + Q6_K covers most of its bytes |
| Qwen3-VL-8B-UD-Q4_K_XL | dense Q4_K_XL | 40.19 / 40.15 | 53.11 / 53.08 | **+32.2%** | Q4_K served as of 0006; its dominant format |
| RVN-Qwen3.8-27B-Q3_K_M | dense, mostly Q3_K_M | 14.08 | 16.13 | **+14.6%** | Q3_K is 353 tensors / 54.4% of bytes and **not implemented**; +6.0% of this is the in-place repack alone |
| GLM-4.7-Flash-23B-A3B-IQ4_XS | MoE IQ4_XS | 46.19 | 46.70 | +1.1% | expert matvecs unreachable; residual dense tensors only |
| gemma-4-26B-A4B-IQ4_XS | MoE IQ4_XS | 53.55 | 53.50 | 0.0% | same |

Bracketed cells are two rounds of six reps in one session. The spread, not a single number, is what the pack
carries now: it states which workloads the technique serves.

**In-place repack — controlled A/B, one binary, `GGML_CUDA_NO_SM60_LUT_INPLACE`:**

| model | peak VRAM, second copy | peak VRAM, in place | effect |
|---|---:|---:|---|
| RVN-Qwen3.8-27B-Q3_K_M | 16,267 MiB | 14,367 MiB (−11.7%) | **+6.0%**; Q4_K coverage 59/122 → 122/122 |
| Qwen3-VL-8B-UD-Q4_K_XL | 9,293 MiB | 5,551 MiB (−40.3%) | neutral |
| LFM3-1.7B-Q5_K_M | 2,453 MiB | 1,747 MiB (−28.8%) | not measured separately |

**Quality — the part that had to be rewritten, and the reason this gate is stated this way.** The `--chunks 4`
perplexity identity (32.0212 ± 3.50393 in both arms) is **a null on the LUT**: with four chunks the prefill is
batched, batched matmuls go through mmq/cuBLAS, and the LUT is never entered. The comparison that exercises the
kernel is `-b 1`: **29.5944 stock vs 29.5379 all-LUT, 0.19% apart**. Greedy 96-token text at temperature 0 is
byte-identical on the 8B and on 2 of 3 LFM3 prompts; the 27B diverges around **token 55**, LFM3 around **token
91** on some prompts, at fp32-summation-order near-ties. Not claimed: KL divergence, top-1 agreement over a
corpus, a second corpus, bit-exactness. A missing block barrier between `__threadfence()` and the ticket
`atomicAdd` also made an earlier build nondeterministic; patch 0005 fixed it, which is the strongest argument
for running the gate before quoting the speed.

**The exact commands** are in `README.md` §5 and, in full per-model form, `REPRODUCE.md`:

```bash
git checkout 67107ac
git am /path/to/legacy-fastpath/patches/000*.patch     # 8/8; diff --stat vs base: 5 files, +2199/-2
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j12 --target llama-bench llama-cli llama-perplexity

M=<model>.gguf
GGML_CUDA_NO_SM60_LUT=1 ./build/bin/llama-bench -m $M -p 512 -n 64 -ngl 99 -r 6   # stock
                        ./build/bin/llama-bench -m $M -p 512 -n 64 -ngl 99 -r 6   # patched
# bracket A B B A in one session, six reps a run

# decode-path perplexity (the one that touches the LUT)
                        ./build/bin/llama-perplexity -m $M -b 1 -ngl 99   # 29.5379
GGML_CUDA_NO_SM60_LUT=1 ./build/bin/llama-perplexity -m $M -b 1 -ngl 99   # 29.5944
```

### Retired figures — do not appear in any artifact

| figure | what it was | why retired |
|---|---|---|
| **+7.1%** | the first two-arm close of gate 0.8 (Q5_K + Q6_K LUT, 127.07 / 126.96 vs 118.85 / 118.01) | Q6_K coverage was incomplete, no fusion, no perplexity comparison |
| **+22.4%** | the 5-commit series (patches 0001–0004 + the fusion commit) on the 1.7B, with the `--chunks 4` PPL identity quoted as evidence | superseded by the 8-patch merged state (+22.5% on the same model), and the PPL claim was a null on the LUT |
| **+19.5% / +2.4%** | the staged decomposition of +22.4% (LUT alone, then fusion) | still true for patches 0001–0005 and kept **only** as a labelled mechanism budget in README §2.4; never a headline |

## Remaining known levers, with size

Every row says whether its size is **measured** or an **estimate**, and what the estimate is arithmetic on.
Nothing in the right-hand column is a promise; three of the seven have never been measured at all.

| # | lever | size | measured or estimate |
|---|---|---|---|
| 1 | **Q3_K LUT kernel** | 353 tensors, **54.4%** of the 27B's weight bytes, currently running stock; the 27B gains +14.6% while serving 45.6% of its bytes, so covering the remainder plausibly doubles that model's gain — **order +10–20% on the 27B** | **ESTIMATE**, arithmetic on byte shares; the Q4_K kernel's own contribution to that model was not isolated, so even the direction is not measured for Q3_K |
| 2 | **`ffn_down` / 2048-row shapes** | 1.61 ms of a 6.86 ms token (**24%**) at 164 GB/s, excluded by `ne01 >= 4096`; a variant that wins at 2048 rows exposes that quarter of the token | **ESTIMATE**. The gate exists because the current kernel *regresses* at 2048 rows — measured — so this needs a different kernel shape, not a flag |
| 3 | **Attention kernels** | 1.25 ms of 6.86 ms (**18%**), 55 launches at 32–96 GB/s; the ceiling is the whole 1.25 ms | **ESTIMATE**, and a soft one: nothing here says a LUT-style rewrite helps attention, where the matvecs are small and per-head |
| 4 | **Per-launch overhead on served tensors** | 200–217 GB/s in the engine against **505.6 GB/s** standalone on the same bytes (2.3–2.5×); capture rate end-to-end unknown | gap **measured**, mechanism and capturable share **not measured** — `ncu` returns `ERR_NVGPUCTRPERM` and `nsys` cannot import its own trace on this host |
| 5 | **MoE expert path** | measured **0%** on two MoE models (46.19 → 46.70, 53.55 → 53.50); requires a per-expert / `MUL_MAT_ID` kernel that does not exist | **measured null**, size of a fix **unknown and not attempted** |
| 6 | **Raising/lowering the row gate, per-shape tuning** | the fusion bought **+2.4%** and the LUT **+19.5%** on the 1.7B, so scheduling and gating are minor levers on that model; nothing measured beyond the `4096` cut | **measured** on the 1.7B (staged, patches 0001–0005); anything further is **ESTIMATE** |
| 7 | **CPU pre-AVX2 GEMV** | one core reads 16.8 GB/s in numpy, the Q5_K_M GEMV consumes 5.7 — **2.9×** on the table | gap **measured**, implementation **not started** |

Ranking for effort, stated plainly: **#1 first** (a whole format, a measured 54.4% of one model's bytes), then
**#5** if MoE is in scope at all (it is the only lever worth nothing today), then **#2**. #3 and #4 are research
problems with no profiler available on this host.

## Gate 0.9 — the reproduction gate — open

The per-model table is one host, one card, one build, one session, one patch series. It has not been reproduced
by anyone, including us on a second machine. That is now the only thing standing between this pack and
publication.

**The rule:** no link goes out, and no artifact leads with a delta without the words "single host, not
independently reproduced", until one of the following has happened:

1. **A second machine reproduces it.** A different host with an sm_60 card applies the 8 patches (the series
   whose tip is `d1d9942`; local hashes will differ under `git am`), runs the `REPRODUCE.md` commands, and
   reports a delta in the same direction of at least **+11%** on
   the 1.7B (half the effect, to allow for a slower host and a different memory clock), with the dispatch proven
   the same way and the `-b 1` perplexity comparison rerun. A result between 0 and +11% downgrades the headline
   to "between 0 and 22% depending on host"; a null or a regression means the headline changes to that result and
   the pack is rewritten again.
2. **Or a second person reproduces it.** Someone who is not us rebuilds `d1d9942` and reports numbers inside the
   bracketed spreads above. Their build flags, model file hashes and driver version get recorded next to ours.

A partial reproduction counts, and should be recorded as what it is: a second host that reproduces the 1.7B but
not the 8B is informative, and a Q3_K-dominant model reproducing at +14.6% ± a couple of points is the check
that matters for the coverage claim.

Either way the record goes into this file, dated, with the raw `llama-bench` output — not a summary of it.

Until then, every artifact in `posts/` carries the single-host qualifier. The failure mode this gate exists to
prevent is the same one 0.8 existed to prevent: a number that is true where it was measured, quoted where it was
not.

## Stage 1 — the link targets, in order

Order matters: the upstream thread is the only venue where the audience already owns this hardware, and it is
the only one where a correction to our numbers is likely to arrive.

| # | target | exact destination | what counts as landed | expected referrer string |
|---|---|---|---|---|
| 1.1 | llama.cpp issue #27721 | one comment from `posts/llamacpp-27721-comment.md`, with the repo linked at the end | comment has a permalink; not edited within 1h of posting | `github.com` (does **not** count as external — this is for credibility, not reach) |
| 1.2 | r/LocalLLaMA | text post from `posts/reddit-hn-blurb.md`, repo link in the body (not a link post) | post is live and not removed by automod after 1h | `reddit.com` |
| 1.3 | Hacker News | URL submission, line 1 in the text field | submission id returned, and it survives 1h | `news.ycombinator.com` |
| 1.4 | (optional, only if 1.2 and 1.3 both die) | one Pascal-adjacent venue where a P100 owner would actually read it | link live | depends on venue |

Do not post 1.1 and 1.2 on the same day if it can be avoided: if the upstream comment draws a correction to
a number, the Reddit post should carry the corrected number.

## Stage 2 — verification (the only part that decides pass/fail)

The traffic API requires push access (our token has `repo`) and **only reports the last 14 days**, so every
check must be snapshotted to disk or the data is gone.

```bash
R=doteyeso-ops/legacy-fastpath
mkdir -p ~/publish/legacy-fastpath/ledger

# referrers — the pass/fail number
gh api repos/$R/traffic/popular/referrers \
  --jq '.[] | [.referrer, .count, .uniques] | @tsv' \
  | tee ~/publish/legacy-fastpath/ledger/referrers-$(date +%F).tsv

# views / clones / stars — context, not the verdict
gh api repos/$R/traffic/views  --jq '{count, uniques}' \
  | tee ~/publish/legacy-fastpath/ledger/views-$(date +%F).json
gh api repos/$R/traffic/clones --jq '{count, uniques}' \
  | tee ~/publish/legacy-fastpath/ledger/clones-$(date +%F).json
gh api repos/$R --jq '{stars: .stargazers_count, forks: .forks_count, watchers: .subscribers_count}' \
  | tee ~/publish/legacy-fastpath/ledger/repo-$(date +%F).json

# which page inside the repo is being read — tells you whether the table or the prose landed
gh api repos/$R/traffic/popular/paths --jq '.[] | [.path, .count, .uniques] | @tsv'

# did the upstream thread respond to the comment at all (credibility, not reach)
gh api repos/ggml-org/llama.cpp/issues/27721/comments \
  --jq '.[] | [.created_at, .user.login] | @tsv' | tail -5
```

Caveat worth stating out loud: `traffic/popular/referrers` shows the top 10 referrers only, and it can lag.
A single visit from a forum will not appear. That is why the thresholds below are set at a count that a real
posting produces and a stray crawler does not.

## Stage 3 — pass/fail

Measured at **T+14** from the first external link (T+7 for an early read). Write the verdict into this file
with the date and the raw tsv attached.

| verdict | condition |
|---|---|
| **FAIL** | referrers list is empty, or every row is `github.com` / `github.com`-internal after 14 days |
| **PASS** | ≥1 non-`github.com` referrer row with `count ≥ 10` |
| **STRONG PASS** | ≥2 distinct non-`github.com` referrers, or any upstream reply/commit that cites the measurement |

Secondary signals, recorded but not part of the verdict: stars ≥5, an issue comment from someone who reran a
number, a `traffic/popular/paths` row for `posts/research-post.md` (means people read past the tables).

Current baseline to beat, from the RX 580 artifact: **1 star, 0 forks, 0 external referrers.** A result that
matches that is a failure regardless of how good the numbers in the tables are.

## Stage 4 — if it fails

Failure here is informative and should be published as such, in the same repo, because that is the only thing
that distinguishes this attempt from the last one:

- Do **not** repost the same link to the same venue. A second submission resets nothing and pollutes the
  referrer data for the next 14 days.
- Record the actual numbers (views, clones, referrers, stars) in a `DISTRIBUTION.md` alongside the result,
  with the date.
- Change one variable, not three: either the venue (a place where P100 owners are, e.g. a Pascal-specific
  forum rather than a general ML subreddit) or the artifact (a patch series someone can `git apply`, rather
  than a measurement repo).
- The honest conclusion if Stage 3 fails twice: the finding is correct and the audience does not exist at
  this size. That is a publishable sentence and it is cheaper than a third attempt.

## Timeline

| day | action |
|---|---|
| T-1 | Stage 0 complete, including 0.5, 0.7 and **0.9 (independent reproduction)** |
| T+0 | 1.1 (upstream comment) |
| T+1 | 1.2 and 1.3 |
| T+7 | first verification snapshot, written into this file |
| T+14 | verdict, PASS/FAIL, recorded with the raw tsv |

Hard stop at T+14. No extensions, no "one more venue" — that is how the last artifact ended up with 3 views.
