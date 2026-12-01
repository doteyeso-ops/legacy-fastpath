# Long video by segment chaining — measured

One long render is the expensive way to get length: self-attention is O(T²) in frames, so cost grows
faster than footage. Chaining short segments keeps every render inside the cheap part of that curve, and
each segment starts on the previous segment's literal last frame so identity carries instead of being
re-invented from a prompt.

## Measured (Wan 2.1 I2V 14B + Lightx2v distill, 832×480, 4 steps, cfg 1.0, shift 5.0)

| approach | video | wall | s per video-second |
|---|---:|---:|---:|
| one render, 81 frames | 5.06 s | ~1320 s | 261 |
| **chain of 3 × 33 frames** | **6.19 s** | **1203.8 s** | **194.6** |

Per-segment times were flat — 400.6 / 422.9 / 380.3 s — which is what makes it a pipeline rather than a
trick: cost per segment doesn't drift, so N segments is predictable.

**25% cheaper per second, and 22% more footage in less time.** Length is now bounded by patience, not by
VRAM or attention.

## The seam, quantified

Frame-to-frame mean absolute difference across the concatenated clip:

| | delta |
|---|---:|
| within-segment motion | 3.77 |
| seam 33→34 | 7.22 |
| seam 66→67 | 7.01 |

Each cut is ~1.9× the local motion — a visible pop, not a failure. The cause is exactly what the frame
review predicted: the water jet is the highest-frequency element in frame and each segment re-invents its
shape from a still.

Two ways to close it:

1. **FLF2V (first-last-frame)** — give the model *both* anchors, so segment N+1 is told to end on the
   frame segment N+1 will start from. `WanFirstLastFrameToVideo` is in ComfyUI; the weights were pulled
   (`wan2.1-flf2v-14b-720p-Q3_K_M.gguf`, 8.6 GB, 1304 tensors). Use the 720p-trained FLF2V weights for
   this rather than layering the 480p i2v distill LoRA on top of an untested pairing.
2. **Overlap + discard** — render one extra frame of overlap at each seam and drop the duplicate, or
   cross-fade 2–3 frames. Cheap, works with the chain above, hides ~1 frame of mismatch.

## Reproduce

```
python3 chain_clip.py --still still.png --prompt "..." --segments 3 --frames 33 \
    --steps 4 --cfg 1.0 --shift 5.0 --out /tmp/chain.webm
```

Seam check (this is the acceptance test, not an impression):

```
ffmpeg -i chain.webm frame-%03d.png
# frame-delta spike at 33 and 66 vs the within-segment mean is the seam
```
