# What we did, in plain terms

## The short version

We made a 2016 graphics card run AI language models up to a third faster, without changing the models, the
answers, or the card. An 8-billion-parameter model went from **40 to 53 words per second**. A smaller one went
from 119 to 145. The card is a Tesla P100 — eBay money, datacenter surplus, the kind of thing people assume is
e-waste.

## Why the card was slow

Every problem in this kind of AI comes down to one thing: **how fast can you read the numbers**.

A language model is a few billion numbers — "weights" — stored in the card's memory. To produce one word, the
card has to read all of them, over and over. That sounds wasteful, and it is: it's why these models are
memory-speed problems, not thinking-speed problems.

This card can read about **540 gigabytes per second**. On paper that's fine. In practice, the standard software
was using only about **148** of it — a quarter of the card. That's not a tuning problem; it's a missing piece of
hardware being worked around badly.

## The missing instruction

Modern NVIDIA cards have a single instruction that multiplies four pairs of small numbers and adds them up at
once. It's called DP4A, and it's the workhorse for compressed AI weights.

The P100 doesn't have it. Neither does any card in its exact generation — it's the one Pascal chip that shipped
without the instruction. So the software has to fake it, the way you'd fake multiplication if you only had
addition: four byte extractions, four multiplies, an add, per group of four weights. Nine steps where one
should do.

Other people optimizing "old NVIDIA cards" this year were working on the P40 and the GTX 1080, which **do** have
that instruction. Those cards already reach 85% of their memory speed — there's almost nothing left to win. The
P100 was skipped because it was the awkward one, and nobody had measured how much it was losing.

## What we changed

We stopped doing the arithmetic and started looking up the answer.

Compressed weights are stored in small groups of bits. There are only a handful of possible values, so you can
precompute — once per group — a little table of "if the bits look like this, the answer is that." Then each
weight costs a **table lookup** instead of an extract-and-multiply chain. The card spends its time reading
memory, which is what it's actually good at, instead of doing the same arithmetic nine times.

On a synthetic test this took the card from 148 GB/s of useful throughput to **505 GB/s** — 87% of its measured
memory speed. In a real model the gain is smaller, because a real model has other work between the matrix
multiplies: that's where **+22% to +32%** comes from rather than the theoretical 3×.

## What it's worth, by model

| model | before | after | change |
|---|---:|---:|---:|
| 8B, 4-bit (the common case) | 40 words/s | **53** | **+32%** |
| 1.7B, 5-bit | 119 | **145** | **+22%** |
| 27B, 3-bit | 14 | 16 | +15% |
| 23B "mixture of experts" | 46 | 47 | ~0% |
| 26B "mixture of experts" | 54 | 54 | 0% |

The last two rows are flat on purpose. Those models only read a fraction of themselves per word — they're
already fast for their size — and they take a different code path that this work doesn't touch. Anyone claiming
a universal speedup is either measuring wrong or generalizing from one model.

## Is the output the same?

Almost exactly. Two decimals of a standard quality score separate the two versions (29.59 vs 29.54 — the patched
one is marginally lower, which is noise, not damage). Asked to write a function, both versions produce
**character-for-character identical text** on most prompts.

On some prompts one word differs, always where the model was genuinely torn between two equally good choices —
the kind of thing that changes if you re-run the same model twice. The cause is that the table method adds
numbers in a slightly different order, and floating-point addition is order-sensitive. Every fast kernel in
existence has this property; it's why the check is "does quality move by a meaningful amount" rather than
"are the bits identical."

## What this does not speed up

- **Image generation** (ComfyUI, Stable Diffusion): a completely different pipeline that runs on PyTorch, not
  the code we patched.
- **Text-to-3D**: same reason.
- **Reading long prompts** ("prefill"): measured unchanged. It's compute-bound and was already near the card's
  arithmetic limit.
- **Mixture-of-experts models**: measured ~0%, as above.
- **Linux drivers, browser, games**: nothing at the driver or system level changed. This is one program.

## How big is this actually

Honest framing: this is not "a dead card beats a 4090." It's "a card everyone wrote off was running at a quarter
of its memory speed because of one missing instruction, and fixing that properly recovers a fifth to a third of
its speed on the workloads that matter."

For a used card in the low hundreds of dollars, going from 40 to 53 words per second is the difference between
"unusable for interactive work" and "fine." That's the real output of this: not a record, a usable machine.

And it's a patch, not a fork — eight small additions to the most widely used local-inference engine, gated so
that nothing changes on any other hardware. Anyone can apply it, re-run the measurement, and check our numbers.
That's the whole point.
