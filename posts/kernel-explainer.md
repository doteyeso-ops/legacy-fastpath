# Why a 2016 graphics card picks up 32% on one model, 22% on another, and nothing on two others

Three different models, one graphics card from 2016, one change to how the weights are read. Same card, same
engine, same build, and the control arm is a single environment variable — so none of the difference below can
come from a build difference:

| model | what it is | tokens per second before | after | change |
|---|---|---:|---:|---:|
| Qwen3-VL-8B | a dense 8-billion-parameter model | 40.2 | **53.1** | **+32%** |
| LFM3-1.7B | a dense 1.7-billion-parameter model | 118.7 | **145.5** | **+22%** |
| RVN-Qwen3.8-27B | a 27-billion-parameter model, mostly in a format we did not handle | 14.1 | **16.1** | **+15%** |
| GLM-4.7-Flash-23B-A3B | a "mixture of experts" model | 46.2 | 46.7 | +1% |
| gemma-4-26B-A4B | another mixture of experts | 53.6 | 53.5 | 0% |

The spread is the honest headline, and it is the most useful thing in this pack: it tells you before you try it
whether your model is one of the ones this helps. The reason for each row is in "Why the zeros" below.

> **In plain terms.** To produce one word, the card has to read the model's entire weight file out of its
> memory — around 1.2 gigabytes for the small one. The reading is not the slow part. This chip shipped before
> the instruction that multiplies four small whole numbers at once existed, so the software builds that
> multiplication out of pieces: unpack, widen, multiply one at a time, add — about nine steps where a newer card
> takes one. While it does that, the memory system sits idle. Our change replaces those steps with a small
> table kept in fast memory: four lookups per eight numbers, no per-number conversion. Then we noticed two of
> the model's matrices are fed the same input, so we do both in a single pass instead of paying the setup twice.
> And we rearrange the weights inside the space they already occupy, so none of this costs extra memory. On the
> models that are stored in the formats we handle, that is worth 15 to 32 percent more words per second. On the
> models that are not, it is worth nothing, and the table above says so instead of hiding it.

## What one word costs

The 1.7B model is 1.7 billion numbers stored at well under a byte each: 1.2 gigabytes of file. Every number
contributes to every output, so one word means reading all of it. The card reads at roughly 540 gigabytes per
second, so 118.7 words per second means moving 148 gigabytes per second — about a quarter of what the hardware
can do, with three quarters of the memory system idle while the card works on what it read.

After the change, the same model produces 145.5 words per second: 181 gigabytes per second, or a third of what
the card can read. The remaining two thirds is the rest of the work: attention, the matrices too small to
qualify, and the fixed cost of starting each little job.

## Why three quarters was idle

Reading is not the slow part. This card has no single instruction that multiplies four small whole numbers —
later cards do. So the software assembles the multiplication from pieces: about nine steps where a newer card
takes one. The card is not waiting for data, it is waiting for arithmetic, and while it waits the memory system
has nothing to do. That is also why a more compressed model is not proportionally faster: there are still as
many arithmetic steps as numbers.

## What the change does

Eight four-bit numbers have only 256 possible arrangements. Whatever those eight are, the contribution they make
can only be one of 256 values. So work all 256 out in advance, once, and keep them in shared memory — a small,
very fast scratchpad beside each processor. After that every group of eight numbers costs four lookups and three
additions: no unpacking, no widening, no multiplying one number at a time. The work is replaced, not sped up.

Two smaller changes ride along. The "gate" and "up" matrices both read the same input row and write two halves
of one result; they were two separate launches and are now one, which took the pair from **100 microseconds to
83**. And the rearranged weights used to need a second copy in memory; now they are written over the originals
in place, because the arrangement happens to be exactly the same size. That last one is not a speed trick at
all — it is a memory trick, and on the 27B model it was worth **6%** on its own, because before it, a second
copy of every rearranged matrix simply did not fit on a 16 GB card and the kernel had to give up on it.

## Where the 22% comes from (the 1.7B)

Inside the engine the kernel is only allowed to handle the large matrices — 7680 rows by 2048, about 11
megabytes each, or bigger. On one of those it moves data at **200 to 217 gigabytes per second**, where the
engine's own code manages **169.6**. That is 1.18 to 1.28 times faster on the part it touches, which becomes
**19.5%** for the whole word once the other matrices, the attention, and everything else are counted. The fused
pair is another **2.4%**. (Those two numbers were staged on the earlier five-patch build of the same series; on
the final eight-patch build the 1.7B measures +22.5% end to end including memory headroom.)

Where the 6.86 milliseconds of a word then goes: the fused gate/up pair is 1.99 ms, the `ffn_down` matrix
1.61 ms, the attention group 1.25 ms, and non-matrix work 1.14 ms — about 6 ms accounted for. Attention is
55 separate launches running at 32–96 gigabytes per second, which is the worst efficiency on the card and the
part this change does not touch at all.

Two things cap the result, and neither is mysterious. The kernel is fast while it is running, but each launch
has a fixed cost, and on an 11-megabyte matrix that fixed cost is no longer small: the same matrix moves at
**505.6 gigabytes per second** when the kernel runs on its own with nothing else around it, and only 200–217
inside the engine. Fusing two launches into one recovered 17% of that gap on the pair, not all of it. And on the
smaller matrices the kernel is slower than the engine's own code, so it is switched off for those.

## Why the zeros

Two of the five models gained nothing, and the reason is mechanical rather than disappointing.

**The two "mixture of experts" models (46.2 → 46.7, and 53.6 → 53.5).** These models keep many small sets of
weights and pick a few per word. Those picks go through a different part of the engine that our kernel is not
connected to at all. Measured twice, on two models, both flat. Not a small gain waiting to be tuned — a
different piece of work.

**The 27B model is the interesting one (14.1 → 16.1).** Most of its weights — 54.4% of the bytes, 353 separate
matrices — are stored in a format called Q3_K, and we did not write a kernel for Q3_K. So more than half of that
model still runs the old code no matter what we do. Its 15% comes entirely from the minority that we do handle,
and 6 points of that 15% came from the in-memory rearrangement above, not from arithmetic at all. If you have a
model stored mostly in that format, expect this number or less, and expect the next real gain to come from
supporting the format rather than from tuning the kernel.

## What the numbers do and do not say about quality

The flattering version of this claim — "perplexity unchanged, output identical" — is not what we measured, so
here is the precise version.

- **The identical perplexity you may have seen quoted is a null.** With the usual four-chunk setting, the
  prompt processing is batched, batched work goes through a different code path, and our kernel never runs. Two
  identical numbers there say the change did not disturb the rest of the engine. They say nothing about the
  path we changed.
- **The setting that does exercise it** is single-batch (`-b 1`): perplexity **29.5944 before, 29.5379 after** —
  **0.19% apart**, the new path slightly lower.
- **Greedy output, 96 words at temperature zero:** byte-identical on the 8B model and on two of three prompts
  for the 1.7B. On the 27B the two builds diverge around word 55, and on the 1.7B around word 91 on some
  prompts — where two candidate words were a coin flip and the arithmetic rounds differently in the last digit.
  The final answers were the same. It is a difference, so it is not "identical output on every prompt".

One more thing worth saying: an early version of this kernel produced *different output on the same input*,
twice in a row. The cause was a missing barrier between two steps of a reduction, so the last block of the GPU
could sum partial results before another block had published them. Fixing it removed the nondeterminism. The
broken version looked fast too, which is the whole argument for testing correctness before quoting a speed.

## What 2.39× does and does not mean

**2.39× means this, and only this:** in a test program of our own, on one card, a kernel read and used the same
bytes 2.39 times faster than llama.cpp does on the same kind of calculation. Within that test it reaches 80% of
the speed of a version that does no arithmetic at all, where llama.cpp's equivalent reaches 29%. Run against
the model's real data instead of the test's simplified data, the same kernel is **2.06×** the careful scalar
version of itself — still a large gain, and 2.39 was never the right number to quote for it.

**What the engine actually delivered is the table at the top**: 32%, 22%, 15%, 1%, 0%. Not one number, because
the change only applies to models made mostly of the formats it handles.

What that means is narrower and more useful than any single percentage. The limit on this card was never the
silicon. It was a piece of software shaped for hardware that came later, and a measurable part of it is
reachable today by changing only how the weights are consumed: same file, same model, same answers, plus a
little more memory headroom. It is also not portable upward — newer Pascal cards have the missing instruction
and already run at most of their bandwidth, so this is a fix for the one Pascal generation that shipped without
it. That is a fixable kind of slow, and the next format is the next piece of work.
