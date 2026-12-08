"""RIFE makes the frame in the middle of two real frames. Runs in a Python that has PyTorch, not in Blender.
    python rife_step.py job.json
The RIFE model (version 4.25, MIT licence, by hzwer) is in the rife folder next to this file.
job.json: {"frames": [4, 6], "folder": finished frames, "out": folder, "compare": true/false, "result": result.json}
compare = the real frame exists too: measure how close RIFE is, in dB (PSNR)."""
import sys, os, json, time, math
import cv2, numpy as np, torch
RIFE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rife"); sys.path.insert(0, RIFE)
from IFNet_HDv3 import IFNet
job = json.load(open(sys.argv[1]))
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
weights = torch.load(os.path.join(RIFE, "flownet.pkl"), map_location="cpu")
model = IFNet(); model.load_state_dict({k.replace("module.", ""): v for k, v in weights.items()}, strict=False)
model.to(device).eval()


def tensor(img):
    h, w = img.shape[:2]                               # RIFE wants sizes that divide by 64
    t = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255
    return torch.nn.functional.pad(t, (0, -w % 64, 0, -h % 64))


def picture(f):
    p = os.path.join(job["folder"], f"{f:04d}.png"); img = cv2.imread(p)
    if img is None:
        sys.exit("missing picture " + p)
    return img


db, t0 = {}, time.time()
for f in job["frames"]:
    a, b = picture(f - 1), picture(f + 1)
    with torch.no_grad():
        m = model(torch.cat((tensor(a), tensor(b)), 1), 0.5, [16, 8, 4, 2, 1])[2][-1]       # 0.5 = the moment in the middle
    img = (m[0] * 255).clamp(0, 255).byte().cpu().numpy().transpose(1, 2, 0)[:a.shape[0], :a.shape[1]]
    cv2.imwrite(os.path.join(job["out"], f"{f:04d}.png"), img)
    if job["compare"]:
        e = ((picture(f).astype(float) - img) ** 2).mean()
        db[f] = 10 * math.log10(255 ** 2 / e) if e > 0 else 99.0
json.dump(dict(db=db, seconds=time.time() - t0), open(job["result"], "w"))
