"""Chain short i2v segments into a long clip, using each segment's last frame as the next start.

Why: attention is O(T^2) in frames, so one long render costs more than the same footage cut into
segments. Measured on this box (Wan 2.1 I2V 14B + Lightx2v distill, 832x480, 4 steps):
    33 frames (2.1 s)  = 398 s
    81 frames (5.1 s)  = ~1320 s
    2 x 33 frames      = ~796 s for 4.2 s   -> 190 s per second of video
    1 x 81 frames      = ~1320 s for 5.1 s  -> 259 s per second of video
So chaining is ~27% cheaper per second AND makes length unbounded: you stop when the story ends,
not when VRAM or attention does.

Continuity: segment N+1 starts on the literal last frame of segment N, so identity carries. There is no
overlap frame by default -- pass --overlap 1 to duplicate one frame at the seam if the cut is visible.
"""
import argparse, json, os, shutil, subprocess, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
IN_DIR = "/home/user/ComfyUI/input"
WORK = "/tmp/chain"


def post(graph):
    body = json.dumps({"prompt": graph, "client_id": "chain"}).encode()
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


def graph(start_name, prompt, neg, seed, frames, w, h, steps, cfg, shift, fps, lora, strength, tag):
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "wan2.1-i2v-14b-480p-Q4_K_M.gguf"}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5-xxl-encoder-Q4_K_M.gguf", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": start_name}},
        "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "6": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["5", 0], "image": ["4", 0], "crop": "center"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 0]}},
        "9": {"class_type": "WanImageToVideo",
              "inputs": {"positive": ["7", 0], "negative": ["8", 0], "vae": ["3", 0],
                         "width": w, "height": h, "length": frames, "batch_size": 1,
                         "clip_vision_output": ["6", 0], "start_image": ["4", 0]}},
        "11": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["10", 0] if lora else ["1", 0], "shift": shift}},
        "12": {"class_type": "KSampler",
               "inputs": {"model": ["11", 0], "positive": ["9", 0], "negative": ["9", 1], "latent_image": ["9", 2],
                          "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                          "scheduler": "simple", "denoise": 1.0}},
        "13": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["12", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}},
        "14": {"class_type": "SaveWEBM", "inputs": {"images": ["13", 0], "filename_prefix": tag,
                                                    "codec": "vp9", "fps": fps, "crf": 30}},
    }
    if lora:
        g["10"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": strength}}
    return g


def last_frame(webm, out_png):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.2", "-i", webm,
                    "-frames:v", "1", "-update", "1", out_png], check=True)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--neg", default="static, still image, motionless, frozen, blurry, watermark, text")
    ap.add_argument("--segments", type=int, default=3)
    ap.add_argument("--frames", type=int, default=33, help="frames per segment (snapped to 4n+1)")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--lora", default="lightx2v_i2v14b_480p_rank64.safetensors")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--out", default="/tmp/chain/final.webm")
    ap.add_argument("--fade", type=float, default=0.125,
                    help="crossfade seconds at each seam (0.125 = 2 frames at 16fps; 0 disables)")
    ap.add_argument("--per-segment-timeout", type=int, default=1800)
    a = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    frames = max(5, ((a.frames - 1) // 4) * 4 + 1)
    start_src = a.still
    seg_files, times = [], []

    for i in range(a.segments):
        name = "chain_start_%02d.png" % i
        shutil.copy(start_src, os.path.join(IN_DIR, name))
        g = graph(name, a.prompt, a.neg, a.seed + i, frames, a.width, a.height,
                  a.steps, a.cfg, a.shift, a.fps, a.lora, a.strength, "chain_%02d" % i)
        pid, err = post(g)
        if err:
            print(json.dumps({"segment": i, "error": err})); return 1
        secs, files, st = wait(pid, a.per_segment_timeout)
        if secs is None:
            print(json.dumps({"segment": i, "error": str(st)[:300]})); return 1
        seg = os.path.join(WORK, "seg_%02d.webm" % i)
        grab(files[0], seg)
        seg_files.append(seg)
        times.append(round(secs, 1))
        start_src = last_frame(seg, os.path.join(WORK, "last_%02d.png" % i))
        print(json.dumps({"segment": i, "seconds": round(secs, 1), "frames": frames,
                          "next_start": start_src}), flush=True)

    if a.fade and len(seg_files) > 1:
        dur = frames / float(a.fps)
        inputs = []
        for s in seg_files:
            inputs += ["-i", s]
        filt, prev, combined = [], "0:v", dur
        for i in range(1, len(seg_files)):
            off = max(0.0, combined - a.fade)
            out = "v%d" % i
            filt.append("[%s][%d:v]xfade=transition=fade:duration=%.3f:offset=%.3f[%s]"
                        % (prev, i, a.fade, off, out))
            prev = out
            combined = combined + dur - a.fade
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + inputs +
                       ["-filter_complex", ";".join(filt), "-map", "[%s]" % prev,
                        "-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", a.out], check=True)
    else:
        listing = os.path.join(WORK, "list.txt")
        with open(listing, "w") as f:
            for s in seg_files:
                f.write("file '%s'\n" % s)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", listing, "-c", "copy", a.out], check=True)

    total_s = sum(times)
    out_seconds = len(seg_files) * frames / a.fps
    print(json.dumps({"segments": a.segments, "frames_each": frames, "out_seconds": round(out_seconds, 2),
                      "total_seconds": round(total_s, 1), "s_per_video_second": round(total_s / out_seconds, 1),
                      "out": a.out, "bytes": os.path.getsize(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
