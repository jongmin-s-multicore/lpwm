"""Judgement values of the LPWM cloth-size test: P, P_ED, d, u with episode bootstrap, the class of a size and the comparison with DINO-WM (numpy only).

Input: for every size, arrays of cloth pixels (episodes, 13): `real` (Real), and for every model (an LPWM checkpoint or a DINO-WM run) `pred` (rollout) and `recon` (Enc -> Dec).
  S(x)  = sum over rollout steps 1..12 of the mean over episodes of x                      (pixels summed over steps of the episode mean)
  P     = S(pred) / S(real)                  P_ED = S(recon) / S(real)                    (ratio of sums: the size ratio of the DINO-WM evaluation)
  d     = ln(S(real_s) / S(real_ind)),  real_ind = the ind_test episodes                  (d = 0 for ind)
  u     = -ln(P / P_ED) / d              0 keeps the size, 1 draws it at the ind size; the same formula for d < 0 and d > 0
Bootstrap (B draws, percentiles 2.5 and 97.5 of the draws; the point estimate is not among them): one draw redraws the episodes of the size (the same indices for pred, recon and
real of that size) and, separately, the episodes of ind (for real_ind). The indices come from numpy.random.default_rng([seed, size_index, stream]).integers(0, n, (B, n)) with
size_index = the position of the size in SIZES, stream 0 = the size's episodes, stream 1 = ind's episodes; they do not depend on the model, so every checkpoint and every DINO-WM run
gets the same draws.
Class of a size (the sizes of the design: a026 and a248; a040 and a200 for reference), over the given checkpoints (the last three):
  P_ED gate: if the point P_ED of any checkpoint is outside [0.90, 1.10] the size is "not judged" (the decoder does not draw the size)
  keeps         all u <= 1/3 and all upper interval ends <= 1/3
  pulls         all u >= 2/3 and all lower interval ends >= 2/3
  partly pulls  all 1/3 < u < 2/3 and all intervals inside [1/3, 2/3]
  undecided     anything else
Against DINO-WM (point u of the three runs): all LPWM checkpoints below the smallest DINO-WM u -> "less pulled"; all above the largest -> "more pulled"; else "no difference can be said".
"""
import numpy as np

SIZES = ["a026", "a040", "a060", "a080", "ind", "a125", "a160", "a200", "a248"]
AREA = {"a026": 0.26, "a040": 0.40, "a060": 0.60, "a080": 0.80, "ind": 1.00, "a125": 1.25, "a160": 1.60, "a200": 2.00, "a248": 2.48}
JUDGED = ["a026", "a248"]
REFERENCE = ["a040", "a200"]
B_DEFAULT = 2000
ED_RANGE = (0.90, 1.10)
STEPS = slice(1, 13)
LABEL_KO = {"keeps": "지킨다", "pulls": "당긴다", "partly pulls": "일부 당긴다", "undecided": "가를 수 없음", "not judged": "판정하지 않음 (P_ED 가 0.90-1.10 밖)", "undefined": "값이 없음",
            "less pulled than DINO-WM": "DINO-WM 보다 덜 당긴다", "more pulled than DINO-WM": "DINO-WM 보다 더 당긴다", "no difference can be said": "차이를 말할 수 없다"}


def step_sum(px):
    """S: the pixels of steps 1..12 summed, the mean over episodes (episodes, 13) -> float"""
    return np.float64(np.nanmean(np.asarray(px, dtype=float)[:, STEPS].sum(1)))          # numpy scalar: a zero denominator gives inf / nan, not an exception


def draws(n_size, n_ind, size_index, B, seed):
    """the bootstrap indices of a size: (B, n_size) and (B, n_ind)"""
    i_s = np.random.default_rng([seed, size_index, 0]).integers(0, n_size, (B, n_size))
    i_i = np.random.default_rng([seed, size_index, 1]).integers(0, n_ind, (B, n_ind))
    return i_s, i_i


def _boot_sum(px, idx):
    """S of every draw: px (n, 13), idx (B, n) -> (B,)"""
    return np.nanmean(np.asarray(px, dtype=float)[:, STEPS].sum(1)[idx], axis=1)


def point_and_interval(point, draws_):
    lo, hi = np.percentile(draws_[np.isfinite(draws_)], [2.5, 97.5]) if np.isfinite(draws_).any() else (np.nan, np.nan)
    return [None if not np.isfinite(point) else float(point), None if not np.isfinite(lo) else float(lo), None if not np.isfinite(hi) else float(hi)]


def judge_sizes(data, models, B=B_DEFAULT, seed=0):
    """data[size] = {"real": (n, 13), "pred": {model: (n, 13)}, "recon": {model: (n, 13)}} for every size of SIZES; returns {size: {"area", "d", "real_sum", "models": {model: {P, P_ED, u}}}}
    with [point, lower, upper] triples (u is None for ind)."""
    ind_real = np.asarray(data["ind"]["real"], dtype=float)
    out = {}
    for si, size in enumerate(SIZES):
        if size not in data:
            continue
        real = np.asarray(data[size]["real"], dtype=float)
        n_s, n_i = len(real), len(ind_real)
        i_s, i_i = draws(n_s, n_i, si, B, seed)
        real_s_draw, real_i_draw = _boot_sum(real, i_s), _boot_sum(ind_real, i_i)
        real_sum, real_ind_sum = step_sum(real), step_sum(ind_real)
        with np.errstate(all="ignore"):
            d_point = np.log(real_sum / real_ind_sum)
        with np.errstate(all="ignore"):
            d_draw = np.log(real_s_draw / real_i_draw)
        entry = {"area": AREA[size], "n_episodes": n_s, "real_sum": float(real_sum), "real_ind_sum": float(real_ind_sum), "d": point_and_interval(d_point, d_draw), "models": {}}
        for m in data[size]["pred"]:
            pred, recon = np.asarray(data[size]["pred"][m], dtype=float), np.asarray(data[size]["recon"][m], dtype=float)
            with np.errstate(all="ignore"):
                p_pt, ed_pt = step_sum(pred) / real_sum, step_sum(recon) / real_sum
                p_draw, ed_draw = _boot_sum(pred, i_s) / real_s_draw, _boot_sum(recon, i_s) / real_s_draw
                if size == "ind":
                    u_pt, u_draw = np.nan, np.full(B, np.nan)
                else:
                    u_pt = -np.log(p_pt / ed_pt) / d_point
                    u_draw = -np.log(p_draw / ed_draw) / d_draw
            entry["models"][m] = {"P": point_and_interval(p_pt, p_draw), "P_ED": point_and_interval(ed_pt, ed_draw), "u": point_and_interval(u_pt, u_draw)}
        out[size] = entry
    return out


def classify(per_model_u, per_model_ed):
    """per_model_u: {model: [u, lo, hi]}, per_model_ed: {model: P_ED point} -> label, reason"""
    if any(e is None for e in per_model_ed.values()) or any(None in v for v in per_model_u.values()):
        return "undefined", "a value is not finite"
    if any(not (ED_RANGE[0] <= e <= ED_RANGE[1]) for e in per_model_ed.values()):
        return "not judged", "P_ED of a checkpoint is outside 0.90-1.10: " + ", ".join(f"{m} {e:.3f}" for m, e in per_model_ed.items())
    u = {m: v for m, v in per_model_u.items()}
    t1, t2 = 1 / 3, 2 / 3
    if all(v[0] <= t1 and v[2] <= t1 for v in u.values()):
        return "keeps", "all u <= 1/3 and all upper interval ends <= 1/3"
    if all(v[0] >= t2 and v[1] >= t2 for v in u.values()):
        return "pulls", "all u >= 2/3 and all lower interval ends >= 2/3"
    if all(t1 < v[0] < t2 and v[1] >= t1 and v[2] <= t2 for v in u.values()):
        return "partly pulls", "all 1/3 < u < 2/3 and all intervals inside [1/3, 2/3]"
    return "undecided", "none of the three conditions holds for all checkpoints"


def compare_dino(lpwm_u, dino_u):
    lo, hi = min(dino_u), max(dino_u)
    if all(u < lo for u in lpwm_u):
        return "less pulled than DINO-WM"
    if all(u > hi for u in lpwm_u):
        return "more pulled than DINO-WM"
    return "no difference can be said"


def judgement(lpwm, dino=None, B=B_DEFAULT, seed=0):
    """lpwm: {checkpoint: {size: {"real", "pred", "recon"}}}, dino: {run: {size: {"real", "pred", "recon"}}} or None -> the json of judgement.json"""
    def regroup(models):
        data = {}
        for m, per_size in models.items():
            for s, arr in per_size.items():
                e = data.setdefault(s, {"real": arr["real"], "pred": {}, "recon": {}})
                e["pred"][m], e["recon"][m] = arr["pred"], arr["recon"]
        return data
    res = {"definition": __doc__, "bootstrap": {"B": B, "percentiles": [2.5, 97.5], "seed": seed,
                                                "rng": "numpy.random.default_rng([seed, size_index, stream]).integers(0, n, (B, n)); size_index = position in SIZES; stream 0 = the size's episodes, 1 = ind's episodes"},
           "checkpoints": list(lpwm), "dino_wm_runs": list(dino) if dino else [], "lpwm": judge_sizes(regroup(lpwm), list(lpwm), B, seed)}
    if dino:
        res["dino_wm"] = judge_sizes(regroup(dino), list(dino), B, seed)
    res["class"], res["vs_dino_wm"], res["checkpoint_spread"] = {}, {}, {}
    for s in JUDGED + REFERENCE:
        if s not in res["lpwm"]:
            continue
        ms = res["lpwm"][s]["models"]
        label, reason = classify({m: v["u"] for m, v in ms.items()}, {m: v["P_ED"][0] for m, v in ms.items()})
        res["class"][s] = {"label": LABEL_KO[label], "label_en": label, "reason": reason, "used_for_the_verdict": s in JUDGED}
        us = [v["u"][0] for v in ms.values()]
        if None in us:
            res["checkpoint_spread"][s] = None
            continue
        res["checkpoint_spread"][s] = {"u_min": min(us), "u_max": max(us), "u_range": max(us) - min(us), "P_min": min(v["P"][0] for v in ms.values()), "P_max": max(v["P"][0] for v in ms.values())}
        if dino and s in res["dino_wm"]:
            du = [v["u"][0] for v in res["dino_wm"][s]["models"].values()]
            dp = [v["P"][0] for v in res["dino_wm"][s]["models"].values()]
            cmp_en = compare_dino(us, du) if label not in ("not judged", "undefined") else label
            res["vs_dino_wm"][s] = {"label": LABEL_KO[cmp_en], "label_en": cmp_en, "lpwm_u": us, "dino_wm_u": du, "dino_wm_P_range": max(dp) - min(dp)}
    return res


def markdown(res):
    L = ["| size | model | P | P_ED | u |", "|---|---|---|---|---|"]
    f = lambda t: "-" if t[0] is None else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    for group in ("lpwm", "dino_wm"):
        for s, e in res.get(group, {}).items():
            for m, v in e["models"].items():
                L.append(f"| {s} ({e['area']}) | {group} {m} | {f(v['P'])} | {f(v['P_ED'])} | {f(v['u'])} |")
    L += ["", "| size | class | reason | vs DINO-WM |", "|---|---|---|---|"]
    for s, c in res["class"].items():
        L.append(f"| {s} | {c['label']} | {c['reason']} | {res['vs_dino_wm'].get(s, {}).get('label', '-')} |")
    return "\n".join(L) + "\n"
