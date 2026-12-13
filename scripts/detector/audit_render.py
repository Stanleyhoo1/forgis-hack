import sys, os, cv2, numpy as np
from ultralytics import YOLO
CL = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]
COL = {"open": (0, 220, 0), "closed": (0, 140, 255)}
m = YOLO(sys.argv[1]); floor = cv2.imread("data/floor.png", 0) > 0
R = "/mnt/c/Users/stanl/Desktop/Projects/forgis-hack/data/detector/real_piles/"
for f in sorted(x for x in os.listdir(R) if x.endswith(".jpg")):
    img = cv2.imread(R + f); r = m(R + f, imgsz=1024, conf=0.4, retina_masks=True, verbose=False, device=0)[0]
    dets = []
    for mk, c, p in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        if floor[mk].mean() < 0.5: continue
        ys, xs = np.nonzero(mk); dets.append((float(xs.mean()), float(ys.mean()), CL[int(c)], float(p), mk))
    ys0 = [d[1] for d in dets]; xs0 = [d[0] for d in dets]
    x0, x1 = int(max(0, min(xs0) - 60)), int(min(1024, max(xs0) + 60)); y0, y1 = int(max(0, min(ys0) - 60)), int(min(768, max(ys0) + 60))
    crop = img[y0:y1, x0:x1].copy(); S = 3.0
    big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    for i, (u, v, c, p, mk) in enumerate(sorted(dets, key=lambda d: (d[1], d[0]))):
        cnts = cv2.findContours(mk[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cnts = [(cc * S).astype(np.int32) for cc in cnts]
        cv2.drawContours(big, cnts, -1, COL[c.split("_")[1]], 2)
        cv2.putText(big, str(i + 1), (int((u - x0) * S) - 8, int((v - y0) * S) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(big, str(i + 1), (int((u - x0) * S) - 8, int((v - y0) * S) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        print(f"{f} #{i + 1}: {c} ({p:.2f})")
    cv2.imwrite(f"../frames_mock/audit_{f}", big)
