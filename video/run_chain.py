"""Chain N image-to-video segments from one still -> one continuous clip, crossfaded.

No camera tricks, no keyframe interpolation: each segment is straight image-to-video with the clip_vision
anchor wired, and each one starts from the REAL last frame the previous segment produced. The motion
therefore comes from the prompt and the model, which is the whole point.

Measured on the P100 (Wan 2.1 14B I2V Q4_K_M, 832x480, 6 steps + lightx2v distill LoRA):
  ~550 s per 33-frame segment, 0.451 optical flow -- the most motion any config produced.
"""
import argparse, json, os, shutil, subprocess, time, urllib.error, urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
IN_DIR = "/home/user/ComfyUI/input"
WORK = "/tmp/chainrun"


def graph(a, img_name, prefix):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": a.unet}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": a.clip, "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": a.vae}},
        "4": {"class_type": "LoadImage", "inputs": {"image": img_name}},
        "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "6": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["5", 0], "image": ["4", 0], "crop": "center"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["2", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": a.negative, "clip": ["2", 0]}},
        "9": {"class_type": "WanImageToVideo",
              "inputs": {"positive": ["7", 0], "negative": ["8", 0], "vae": ["3", 0],
                         "width": a.width, "height": a.height, "length": a.frames, "batch_size": 1,
                         "clip_vision_output": ["6", 0], "start_image": ["4", 0]}},
        "10": {"class_type": "ModelSamplingSD3",
               "inputs": {"model": ["12", 0] if a.lora else ["1", 0], "shift": a.shift}},
        "11": {"class_type": "KSampler",
               "inputs": {"model": ["10", 0], "positive": ["9", 0], "negative": ["9", 1], "latent_image": ["9", 2],
                          "seed": a.seed, "steps": a.steps, "cfg": a.cfg,
                          "sampler_name": a.sampler, "scheduler": a.scheduler, "denoise": 1.0}},
        "13": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["11", 0], "vae": ["3", 0], "tile_size": 256, "overlap": 64,
                          "temporal_size": 32, "temporal_overlap": 8}},
        "14": {"class_type": "SaveWEBM", "inputs": {"images": ["13", 0], "filename_prefix": prefix,
                                                    "codec": "vp9", "fps": a.fps, "crf": a.crf}},
    } | ({"12": {"class_type": "LoraLoaderModelOnly",
                 "inputs": {"model": ["1", 0], "lora_name": a.lora, "strength_model": 1.0}}} if a.lora else {})


def submit(g, tag):
    body = json.dumps({"prompt": g, "client_id": tag}).encode()
    req = urllib.request.Request(BASE + "/prompt", body, {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))["prompt_id"], None
    except urllib.error.HTTPError as e:
        return None, e.read().decode()[:800]


def wait(pid, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = json.load(urllib.request.urlopen(BASE + "/history/" + pid))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                return None, None, str(msgs)[:600]
            if st.get("status_str") == "success":
                files = []
                for o in h[pid]["outputs"].values():
                    files += o.get("images", []) + o.get("gifs", [])
                return time.time() - t0, files, None
        time.sleep(2)
    return None, None, "timeout"


def fetch(im, out):
    q = "?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", ""), im.get("type", "output"))
    open(out, "wb").write(urllib.request.urlopen(BASE + "/view" + q).read())


def last_frame(webm, out):
    d = os.path.dirname(out)
    os.makedirs(d, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.2", "-i", webm,
                    "-update", "1", out], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--negative", default="frozen, static, still image, no motion, blurry, deformed metal, fused chains, watermark, text")
    ap.add_argument("--segments", type=int, default=3)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=8.0)
    ap.add_argument("--sampler", default="uni_pc")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--fade", type=float, default=0.125)
    ap.add_argument("--unet", default="wan2.1-i2v-14b-480p-Q4_K_M.gguf")
    ap.add_argument("--clip", default="umt5-xxl-encoder-Q4_K_M.gguf")
    ap.add_argument("--vae", default="wan_2.1_vae.safetensors")
    ap.add_argument("--lora", default="lightx2v_i2v14b_480p_rank64.safetensors")
    ap.add_argument("--segment-timeout", type=int, default=2400)
    a = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    frames = max(5, ((a.frames - 1) // 4) * 4 + 1)
    src = os.path.join(WORK, "src.png")
    shutil.copy(a.start, src)

    segs, times = [], []
    cur = src
    for i in range(a.segments):
        name = "chain_%02d_in.png" % i
        shutil.copy(cur, os.path.join(IN_DIR, name))
        pid, err = submit(graph(a, name, "chain_%02d" % i), "chain")
        if err:
            print(json.dumps({"segment": i, "error": err})); return 1
        secs, files, err = wait(pid, a.segment_timeout)
        if secs is None:
            print(json.dumps({"segment": i, "error": err})); return 1
        seg = os.path.join(WORK, "seg_%02d.webm" % i)
        fetch(files[0], seg)
        segs.append(seg)
        times.append(round(secs, 1))
        print(json.dumps({"segment": i, "seconds": round(secs, 1), "frames": frames}), flush=True)
        cur = os.path.join(WORK, "last_%02d.png" % i)
        last_frame(seg, cur)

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
                        "-c:v", "libvpx-vp9", "-crf", str(a.crf), "-b:v", "0", a.out], check=True)
    else:
        lst = os.path.join(WORK, "list.txt")
        open(lst, "w").write("".join("file '%s'\n" % s for s in segs))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                        "-c", "copy", a.out], check=True)

    secs_out = len(segs) * dur - max(0, len(segs) - 1) * a.fade
    total = sum(times)
    print(json.dumps({"segments": len(segs), "video_seconds": round(secs_out, 2), "segment_seconds": times,
                      "render_seconds": round(total, 1), "per_video_second": round(total / secs_out, 1),
                      "out": a.out, "bytes": os.path.getsize(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
