#!/usr/bin/env python3
"""Side-by-side internal visual (raw H9 | fine-tuned H9) of the 30 worst H9 seconds of the two APPROVED clips only
(flip_i2, sleepy_t04A; never the internal-only clips or unlabelled training footage).

Worst 30 s = the window of 30 s (sleepy 30 transitions, flip 60) with the most H9 unlinked-arm events
(appear/vanish/split/merge/jump; harness common.transition, source px, gate 16 crop px).

python render.py --preds results/NAME/preds_clips --label NAME -> render/<clip>_{side_by_side.mp4, contact.jpg}
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
from common import clip_frames, load_arms, resample, transition, APPROVED  # noqa: E402
CACHE = HERE.parent / "harness" / "cache" / "h9" / "clips"


def to_src(p, c):
    return p * (c["side"] / 512.0) + np.array([c["left"], c["top"]])


def events_per_transition(frames, preds):
    ev = []
    for a, b in zip(frames[:-1], frames[1:]):
        A = [resample(to_src(p, a["crop"]), 2.0) for p in load_arms(preds[a["uid"]])]
        B = [resample(to_src(p, b["crop"]), 2.0) for p in load_arms(preds[b["uid"]])]
        ev.append(len(transition(A, B, 0.5 * (a["crop"]["side"] + b["crop"]["side"]) / 512.0)["events"]))
    return np.array(ev)


def draw(img, arms, title, n):
    im = img.copy()
    for p in arms:
        q = np.round(p).astype(np.int32)
        cv2.polylines(im, [q], False, (255, 215, 0), 2, cv2.LINE_AA)
        cv2.circle(im, tuple(q[-1]), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (512, 34), (0, 0, 0), -1)
    cv2.putText(im, f"{title}  arms {n}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--label", required=True)
    a = ap.parse_args()
    out = HERE / "render"; out.mkdir(exist_ok=True)
    info = {}
    for clip in APPROVED:
        fr = clip_frames(clip)
        h9 = json.load(open(CACHE / f"{clip}.json")); me = json.load(open(Path(a.preds) / f"{clip}.json"))
        dt = 0.5 if clip.startswith("flip") else 1.0
        W = int(round(30 / dt))
        e9 = events_per_transition(fr, h9); em = events_per_transition(fr, me)
        cs = np.convolve(e9, np.ones(W), "valid")
        s0 = int(np.argmax(cs)); sel = fr[s0:s0 + W + 1]
        info[clip] = dict(start_uid=sel[0]["uid"], frames=len(sel), h9_events=int(e9[s0:s0 + W].sum()), method_events=int(em[s0:s0 + W].sum()))
        vw = cv2.VideoWriter(str(out / f"{clip}_side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4 if dt == 1.0 else 6, (1024, 512))
        tiles = []
        for k, f in enumerate(sel):
            img = cv2.cvtColor(cv2.imread(f["image_abs"]), cv2.COLOR_BGR2RGB)
            A9, Am = load_arms(h9[f["uid"]]), load_arms(me[f["uid"]])
            l = draw(img, A9, f"H9  t={f['time_s']:.1f}s", len(A9)); r = draw(img, Am, a.label, len(Am))
            both = np.concatenate([l, r], 1)
            vw.write(cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
            if k % max(1, len(sel) // 8) == 0 and len(tiles) < 8:
                tiles.append(cv2.resize(both, (512, 256), interpolation=cv2.INTER_AREA))
        vw.release()
        sheet = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles) - 1, 2)], 0)
        cv2.imwrite(str(out / f"{clip}_contact.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "windows.json").write_text(json.dumps(dict(label=a.label, note="INTERNAL USE; approved clips only", **info), indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
