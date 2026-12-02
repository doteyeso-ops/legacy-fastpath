"""Directed chain: keyframes from Qwen-Image, motion from Wan FLF2V, seams crossfaded.

The idea: you don't have to inherit the previous segment's last frame and hope. You can specify where
the shot should BE at the end of each segment, because a still model is cheap and a video model is not.
So the clip becomes a list of beats:

    beats: ["hydrant spraying, wide", "same hydrant, closer", "water pooling at the base, low angle"]

    keyframe 0 (still) ──FLF2V──► segment 0 ──► keyframe 1 (generated)
                             ... crossfade ...

Each segment is anchored at BOTH ends by an image, so the seam is controlled rather than inherited, and
the camera actually goes where you said. This is the directable version of segment chaining.

Measured on the P100: Qwen-Image keyframe ~120 s, FLF2V segment (33f, 832x480, 4 steps + distill LoRA)
~408 s. Three beats = 4 keyframes + 3 segments ~= 28 min for ~6 s of video.
"""
import argparse, json, os, shutil, subprocess, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
IN_DIR = "/home/user/ComfyUI/input"
WORK = "/tmp/directed"


def post(g, tag):
    body = json.dumps({"prompt": g, "client_id": tag}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))["prompt_id"], None
    except urllib.error.HTTPError as e:
        return None, e.read().decode()[:600]


def wait(pid, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                return None, [], st
            if st.get("status_str") == "success":
                files = []
                for o in h[pid]["outputs"].values():
                    for k in ("images", "gifs", "video"):
                        files += o.get(k, [])
                return time.time() - t0, files, st
        time.sleep(2.0)
    return None, [], {"status_str": "timeout"}


def grab(im, out):
    q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""), im.get("type", "output"))
    blob = urllib.request.urlopen(BASE + "/view" + q).read()
    open(out, "wb").write(blob)


def still_graph(prompt, neg, seed, w, h):
    # Z-Image-Turbo: 6B, CFG-free (one forward per step), 8 steps. Measured 70.8 s at 1024^2 warm,
    # 79.8 s at 832x1216 -- ~1.5x faster than Qwen-Image 2.1 turbo at equal pixels.
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "z_image_turbo-Q8_0.gguf"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "lumina2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt + ", not " + neg, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
                                                   "latent_image": ["6", 0], "seed": seed, "steps": 8, "cfg": 1.0,
                                                   "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "beat"}},
    }


def flf_graph(s_name, e_name, prompt, neg, seed, frames, w, h, steps, cfg, shift, fps, lora, strength, tag):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "wan2.1-flf2v-14b-720p-Q3_K_M.gguf"}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5-xxl-encoder-Q4_K_M.gguf", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": s_name}},
        "5": {"class_type": "LoadImage", "inputs": {"image": e_name}},
        "6": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "7": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["6", 0], "image": ["4", 0], "crop": "center"}},
        "8": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["6", 0], "image": ["5", 0], "crop": "center"}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 0]}},
        "11": {"class_type": "WanFirstLastFrameToVideo",
               "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["3", 0],
                          "width": w, "height": h, "length": frames, "batch_size": 1,
                          "clip_vision_start_image": ["7", 0], "clip_vision_end_image": ["8", 0],
                          "start_image": ["4", 0], "end_image": ["5", 0]}},
        "13": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["12", 0] if lora else ["1", 0], "shift": shift}},
        "14": {"class_type": "KSampler",
               "inputs": {"model": ["13", 0], "positive": ["11", 0], "negative": ["11", 1],
                          "latent_image": ["11", 2], "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "15": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["14", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}},
        "16": {"class_type": "SaveWEBM", "inputs": {"images": ["15", 0], "filename_prefix": tag,
                                                    "codec": "vp9", "fps": fps, "crf": 30}},
    } | ({"12": {"class_type": "LoraLoaderModelOnly",
                 "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": strength}}} if lora else {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", required=True, help="'|' separated still prompts, in shot order")
    ap.add_argument("--start", default=None, help="image for beat 0 (else generated)")
    ap.add_argument("--motion", default="heavy rain, water spraying hard, puddles rippling, slow camera push")
    ap.add_argument("--neg", default="blurry, deformed hardware, watermark, text, static, frozen")
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--lora", default="lightx2v_i2v14b_480p_rank64.safetensors")
    ap.add_argument("--fade", type=float, default=0.125)
    ap.add_argument("--out", default="/tmp/directed/final.webm")
    a = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    beats = [b.strip() for b in a.beats.split("|")]
    frames = max(5, ((a.frames - 1) // 4) * 4 + 1)

    # 1. keyframes
    keys = []
    for i, beat in enumerate(beats):
        if i == 0 and a.start:
            p = os.path.join(WORK, "key_00.png")
            shutil.copy(a.start, p)
            keys.append(p)
            print(json.dumps({"keyframe": i, "reused": a.start}), flush=True)
            continue
        sw = 1216
        sh = max(64, int(round(sw * a.height / a.width / 8)) * 8)
        pid, err = post(still_graph(beat, a.neg, a.seed + i, sw, sh), "beat")
        if err:
            print(json.dumps({"keyframe": i, "error": err})); return 1
        secs, files, st = wait(pid, 1800)
        if secs is None:
            print(json.dumps({"keyframe": i, "error": str(st)[:300]})); return 1
        p = os.path.join(WORK, "key_%02d.png" % i)
        grab(files[0], p)
        keys.append(p)
        print(json.dumps({"keyframe": i, "seconds": round(secs, 1), "path": p}), flush=True)

    # 2. segments between consecutive keyframes
    segs, times = [], []
    for i in range(len(keys) - 1):
        s_name, e_name = "dc_start_%02d.png" % i, "dc_end_%02d.png" % i
        shutil.copy(keys[i], os.path.join(IN_DIR, s_name))
        shutil.copy(keys[i + 1], os.path.join(IN_DIR, e_name))
        g = flf_graph(s_name, e_name, a.motion, a.neg, a.seed + 100 + i, frames, a.width, a.height,
                      a.steps, a.cfg, a.shift, a.fps, a.lora, 1.0, "dc_%02d" % i)
        pid, err = post(g, "dc")
        if err:
            print(json.dumps({"segment": i, "error": err})); return 1
        secs, files, st = wait(pid, 2400)
        if secs is None:
            print(json.dumps({"segment": i, "error": str(st)[:300]})); return 1
        seg = os.path.join(WORK, "seg_%02d.webm" % i)
        grab(files[0], seg)
        segs.append(seg)
        times.append(round(secs, 1))
        print(json.dumps({"segment": i, "seconds": round(secs, 1)}), flush=True)

    # 3. crossfade concat
    dur = frames / float(a.fps)
    if a.fade and len(segs) > 1:
        ins = []
        for s in segs:
            ins += ["-i", s]
        filt, prev, combined = [], "0:v", dur
        for i in range(1, len(segs)):
            off = max(0.0, combined - a.fade)
            out = "v%d" % i
            filt.append("[%s][%d:v]xfade=transition=fade:duration=%.3f:offset=%.3f[%s]" % (prev, i, a.fade, off, out))
            prev, combined = out, combined + dur - a.fade
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + ins +
                       ["-filter_complex", ";".join(filt), "-map", "[%s]" % prev,
                        "-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", a.out], check=True)
    else:
        lst = os.path.join(WORK, "list.txt")
        open(lst, "w").write("".join("file '%s'\n" % s for s in segs))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", a.out], check=True)

    total = sum(times)
    secs_out = len(segs) * dur - max(0, len(segs) - 1) * a.fade
    print(json.dumps({"segments": len(segs), "video_seconds": round(secs_out, 2),
                      "segment_seconds": times, "render_seconds": round(total, 1),
                      "out": a.out, "bytes": os.path.getsize(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
