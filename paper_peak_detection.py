"""파란 점 '중심' 검출 (국소 최대) - 설정 탐색과 중첩 교차검증, 두 맹검 평가자 기준
사용 예) python paper_peak_detection.py --root "<논문 폴더>"
  1) 60장을 제안 방식으로 정합하고 평가자 점을 템플릿 좌표로 옮겨 캐시 (<root>/results/peak_detection/cache.npz)
  2) 설정 격자 탐색 + 척수 분절 단위 중첩 교차검증

평가자는 점의 중심을 찍으므로, 임계값 위 '덩어리'(기존 방식) 대신 파란색 지수 지도의 국소 최대를 점으로 본다
(limb_mapping.py 의 peak 방식).
  지수   : b = B - max(R,G) (기존 방식과 같은 파란색 지수)
  필터   : 조직 안 가우시안(sm) 으로 부드럽게, bg > 0 이면 넓은 가우시안(bg)을 빼서(DoG) 넓게 퍼진 염색을 누름
  임계값 : 필터된 지도의 조직 안 중앙값 + k*MAD 이상인 국소 최대, 서로 md px 이상 떨어진 것만
평가: 점 1:1 헝가리안 매칭(4/6/8 px; 평가자 간과 같은 규칙). 설정은 F1(6 px, 두 평가자 합)으로 고름.
  중첩 교차검증: 척수 분절(C5-C8) 단위로 하나씩 빼고(같은 동물의 사진은 같은 분절 안) 나머지에서 고른 설정을
  뺀 분절에 적용 -> 모든 사진의 '처음 보는 데이터' 성능. 사진 단위 부트스트랩 95% CI.
결과: <root>/results/peak_detection/
"""
import os, sys, json, argparse, itertools, time
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--recache", action="store_true")
A = ap.parse_args()
OUT = os.path.join(A.root, "results", "peak_detection")
os.makedirs(OUT, exist_ok=True)
import limb_mapping as LM
import limb_validation as V


def _mg(x, m, s):
    return ndi.gaussian_filter(x * m, s) / np.maximum(ndi.gaussian_filter(m, s), 1e-3)


def filtered(x, m, sm, bg):
    """조직 안에서만 가우시안 평균(가장자리 배경 0 이 번지지 않게), bg>0 이면 DoG"""
    f = _mg(x, m, sm) if sm else x
    if bg:
        f = f - _mg(x, m, bg)
    return f


def detect_peaks(f, valid, k, md):
    v = f[valid]
    med = np.median(v)
    thr = med + k * np.median(np.abs(v - med)) * 1.4826
    p = peak_local_max(np.where(valid, f, -1e9), min_distance=int(md), threshold_abs=thr, exclude_border=False)
    return p[:, ::-1].astype(float), float(thr)


def one2one(a, b, r):
    if len(a) == 0 or len(b) == 0:
        return 0, len(a), len(b)
    D = np.linalg.norm(a[:, None] - b[None], axis=2)
    C = np.where(D <= r, D, 1e6)
    i, j = linear_sum_assignment(C)
    tp = int((C[i, j] < 1e6).sum())
    return tp, len(a) - tp, len(b) - tp


def f1(t):
    t = np.asarray(t, float).reshape(-1, 3).sum(0)
    tp, fn, fp = t
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ---------------------------------------------------------------- 데이터 (정합 + 평가자 점 캐시)
cache_path = os.path.join(OUT, "cache.npz")
if A.recache or not os.path.exists(cache_path):
    from validation_annotate_gui import load_annotations
    anns = load_annotations(os.path.join(LM.DATA_DIR, "annotations"))
    by_img = defaultdict(list)
    for x in anns:
        by_img[x["image"]].append(x)
    tpls, tms, store = {}, {}, {}
    for k, (img, lst) in enumerate(sorted(by_img.items())):
        view = lst[0]["view"]
        if view not in tpls:
            tpls[view] = LM.load_template(view)
            tms[view] = LM.template_mask(tpls[view])
        tpl, tm = tpls[view], tms[view]
        meth = "tps_dtw" if tpl.get("correspondence") == "dtw" else "tps_arc"     # 제안 방식
        reg = V.register(LM.load_rgba(os.path.join(LM.DATA_DIR, img)), tpl, tm, meth)
        store[f"{k}__warped"], store[f"{k}__tm"] = reg["warped"], tm
        for x in lst:
            store[f"{k}__pts_{x['annotator']}"] = V.forward_points(
                reg, np.array([s_[:2] for s_ in x["spots"]], float).reshape(-1, 2))
        store[f"{k}__meta"] = np.array([img, view, meth])
        print(f"[{k + 1}/{len(by_img)}] {img} ({view}, {meth})", flush=True)
    np.savez_compressed(cache_path, **store)
Z = np.load(cache_path)
n = len({k.split("__")[0] for k in Z.files})
IM = []
for i in range(n):
    img, view, _ = Z[f"{i}__meta"]
    w, tm = Z[f"{i}__warped"], Z[f"{i}__tm"]
    m = (w[..., 3] > 127).astype(np.float32)
    IM.append(dict(image=str(img), view=str(view), seg=str(img).split("/")[0], warped=w, m=m,
                   valid=LM.valid_tissue(w, tm), color=np.where(m > 0, LM.blue_index(w), 0),
                   pts={r: Z[f"{i}__pts_{r}"] for r in ("R1", "R2")}))
SEGS = sorted({d["seg"] for d in IM})
RADII = (4, 6, 8)

# ---------------------------------------------------------------- 격자: 사진별 (tp,fn,fp) 저장
# 1차 탐색(sm 1-3, bg 0/6/10, k 1-4, md 4-10)에서 sm 3, md 10 경계가 골라져 범위를 넓힘.
GRID = list(itertools.product((1.5, 2.0, 3.0, 4.0, 5.0), (0, 10), (1.0, 1.5, 2.0, 3.0), (6, 8, 10, 12, 14)))
T = np.zeros((len(GRID), n, 2, len(RADII), 3), np.int32)       # 설정, 사진, 평가자, 반경, (tp,fn,fp)
NP = np.zeros((len(GRID), n), np.int32)
t0 = time.time()
for i, d in enumerate(IM):
    cache = {}
    for g, (sm, bg, k, md) in enumerate(GRID):
        key = (sm, bg)
        if key not in cache:
            cache[key] = filtered(d["color"], d["m"], sm, bg)
        P, _ = detect_peaks(cache[key], d["valid"], k, md)
        NP[g, i] = len(P)
        for a, rt in enumerate(("R1", "R2")):
            for b, r in enumerate(RADII):
                T[g, i, a, b] = one2one(d["pts"][rt], P, r)
    print(f"[{i + 1}/{n}] {d['image']}  {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(os.path.join(OUT, "grid_counts.npz"), T=T, NP=NP,
                    grid=np.array([list(map(str, g)) for g in GRID]))

R6 = RADII.index(6)
score = lambda g, ids: f1(T[g][ids][:, :, R6])[2]

# ---------------------------------------------------------------- 중첩 교차검증 (분절 단위)
folds, test_T, chosen = [], np.zeros((n, 2, len(RADII), 3), np.int64), {}
for s in SEGS:
    tr = [i for i, d in enumerate(IM) if d["seg"] != s]
    te = [i for i, d in enumerate(IM) if d["seg"] == s]
    best = max(range(len(GRID)), key=lambda g: score(g, tr))
    chosen[s] = GRID[best]
    test_T[te] = T[best][te]
    folds.append(dict(test_segment=s, n_test=len(te), config=str(GRID[best]), train_f1=score(best, tr),
                      test_f1=score(best, te)))
    print("fold", s, GRID[best], round(score(best, tr), 3), "->", round(score(best, te), 3))
pd.DataFrame(folds).to_csv(os.path.join(OUT, "cv_folds.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 기존 방식(덩어리) 같은 규칙
base_T = np.zeros((n, 2, len(RADII), 3), np.int64)
base_n = []
from skimage import measure, morphology
for i, d in enumerate(IM):
    col = d["color"]                  # 논문 기본: B - max(R,G), median + 4 MAD (하한 35), 열림 1 px, 최소 6 px
    v = col[d["valid"]]
    med = np.median(v)
    thr = max(LM.BLUE_MIN, med + 4.0 * np.median(np.abs(v - med)) * 1.4826)
    blue = morphology.remove_small_objects(morphology.binary_opening(d["valid"] & (col > thr), morphology.disk(1)), 6)
    lab = measure.label(blue)
    C = np.array([p.centroid[::-1] for p in measure.regionprops(lab)]).reshape(-1, 2)
    base_n.append(len(C))
    for a, rt in enumerate(("R1", "R2")):
        for b, r in enumerate(RADII):
            base_T[i, a, b] = one2one(d["pts"][rt], C, r)
rr_T = np.array([[one2one(d["pts"]["R1"], d["pts"]["R2"], r) for r in RADII] for d in IM])   # n, radii, 3

# ---------------------------------------------------------------- 요약
rng = np.random.default_rng(20261204)
BOOT = rng.integers(0, n, (2000, n))


def ci(X):
    v = [f1(X[b])[2] for b in BOOT]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def ci_diff(X, Y):
    v = np.array([f1(Y[b])[2] - f1(X[b])[2] for b in BOOT])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


rows = []
for b, r in enumerate(RADII):
    for a, rt in enumerate(("R1", "R2")):
        for name, X in [("component (paper default)", base_T[:, a, b]), ("peak, nested CV", test_T[:, a, b])]:
            p, rc, f = f1(X)
            rows.append(dict(radius=r, rater=rt, method=name, precision=p, recall=rc, f1=f, ci=ci(X)))
        rows.append(dict(radius=r, rater=rt, method="peak CV - component (diff)",
                         f1=f1(test_T[:, a, b])[2] - f1(base_T[:, a, b])[2],
                         ci=ci_diff(base_T[:, a, b], test_T[:, a, b])))
    p, rc, f = f1(rr_T[:, b])
    rows.append(dict(radius=r, rater="-", method="R1 vs R2", precision=p, recall=rc, f1=f, ci=ci(rr_T[:, b])))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "agreement.csv"), index=False, encoding="utf-8-sig")

# 부위별 (6 px)
pv = []
for v in sorted({d["view"] for d in IM}):
    ids = [i for i, d in enumerate(IM) if d["view"] == v]
    for name, X in (("component", base_T), ("peak CV", test_T)):
        for a, rt in enumerate(("R1", "R2")):
            p, rc, f = f1(X[ids][:, a, R6])
            pv.append(dict(view=v, method=name, rater=rt, precision=p, recall=rc, f1=f))
    p, rc, f = f1(rr_T[ids][:, R6])
    pv.append(dict(view=v, method="R1 vs R2", rater="-", precision=p, recall=rc, f1=f))
pd.DataFrame(pv).to_csv(os.path.join(OUT, "agreement_by_view.csv"), index=False, encoding="utf-8-sig")

# 개수 (교차검증 설정)
cv_n = np.zeros(n, int)
for s, cfg in chosen.items():
    g = GRID.index(cfg)
    for i, d in enumerate(IM):
        if d["seg"] == s:
            cv_n[i] = NP[g, i]
cnt = pd.DataFrame(dict(image=[d["image"] for d in IM], view=[d["view"] for d in IM],
                        R1=[len(d["pts"]["R1"]) for d in IM], R2=[len(d["pts"]["R2"]) for d in IM],
                        component=base_n, peak_cv=cv_n))
cnt.to_csv(os.path.join(OUT, "counts.csv"), index=False, encoding="utf-8-sig")

best_all = max(range(len(GRID)), key=lambda g: score(g, list(range(n))))
top = sorted(range(len(GRID)), key=lambda g: -score(g, list(range(n))))[:15]
summ = dict(
    chosen_per_fold={s: list(map(str, c)) for s, c in chosen.items()},
    best_on_all=list(map(str, GRID[best_all])), best_on_all_f1_6px=score(best_all, list(range(n))),
    top15_on_all=[dict(config=list(map(str, GRID[g])), f1=score(g, list(range(n))),
                       spots_per_image=float(NP[g].mean())) for g in top],
    icc={f"{m}_{r}": V.icc21(cnt[[m, r]].values) for m in ("component", "peak_cv") for r in ("R1", "R2")}
    | {"R1_R2": V.icc21(cnt[["R1", "R2"]].values)},
    icc_by_view={v: {f"{m}_{r}": V.icc21(cnt[cnt.view == v][[m, r]].values) for m in ("component", "peak_cv", "R1")
                     for r in ("R1", "R2") if m != r} for v in sorted(cnt.view.unique())},
    best_on_all_spots_per_image=float(NP[best_all].mean()),
    count_mean=cnt[["R1", "R2", "component", "peak_cv"]].mean().round(2).to_dict(),
    count_diff={f"{m}-{r}": [float((cnt[m] - cnt[r]).mean()), float((cnt[m] - cnt[r]).std(ddof=1))]
                for m in ("component", "peak_cv") for r in ("R1", "R2")},
)
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
pd.set_option("display.width", 220)
print(res.round(3).to_string())
print(pd.DataFrame(pv).round(3).to_string())
print(json.dumps(summ, indent=1, default=float))
