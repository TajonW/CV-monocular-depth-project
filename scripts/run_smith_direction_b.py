"""Explore Direction B on the frozen NYU development scene folds."""

import argparse
from collections import defaultdict
import hashlib
import io
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit

from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image
from src.improvement.run_smith_scale_calibration import read_json, read_rows, write_json, write_rows
from src.improvement.run_smith_scene_holdout import scene_groups


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/tables/part3_smith"
OUTPUT = ROOT / "outputs/smith_scale_calibration/nyu_dev_direction_b_v1"
OLD = ROOT.parent / "CV-monocular-depth-project-3"
METRICS = ("absrel", "rmse", "delta1")
FOLDS = tuple(str(i) for i in range(5))
SCALES = {"raw": 1.0, "fixed094": .94, "fixed097": .97}
BANDS = ("near", "middle", "far")
THRESHOLDS = (.30, .40, .50, .60, .70)
KNOT_SCALES = tuple(i / 100 for i in range(88, 105, 2))
CURVES = [(a, b) for a in KNOT_SCALES for b in KNOT_SCALES]
SEED, DRAWS = 3209, 10000
PLAN = {
    "source_commit": "c1cb101f0c473ca8726a197ffe02834ae282c9fe",
    "protocol": "NYU official trainNdxs only. Five frozen outer capture-scene folds. "
                "Course crop [45:471,41:601]; filled GT finite and strictly (0.001,10); clip after all transforms. "
                "Equal image weighting. Report sensitivity excluding capture groups used to fit 0.94.",
    "switch": {"features": ["log full raw median", "(P90-P10)/median of full raw map"],
               "label": "AbsRel(1)-AbsRel(0.94) > 0",
               "classifier": "Train-only population SD and mean. L2 logistic regression lambda 0.1 on both slope coefficients, intercept unpenalized.",
               "threshold_grid": THRESHOLDS,
               "threshold_rule": "Within each outer training set, score inner held-out folds using logistic models from remaining folds. "
                                 "Minimize decision AbsRel, tie by distance to 0.5 then lower threshold. Refit on all outer training images."},
    "bands_m": [2, 4],
    "curve_trigger": {"min_images_each_band_per_fold": 12, "min_scenes_each_band_per_fold": 12,
                      "min_pixels_each_band_per_fold": 20000, "min_abs_near_far_bias_contrast": .015,
                      "min_consistent_folds": 4,
                      "rule": "Raw prediction-based far-minus-near signed bias must have same sign in all 5 folds, "
                              "and absolute magnitude >=0.015 in at least 4. Each band in every fold must meet support limits. "
                              "Scene-equal contrast must share the sign in every fold. This descriptive screen triggers a single predeclared exploratory curve."},
    "curve": {"node_scales": KNOT_SCALES, "grid": "[0.88,1.04] step 0.02 for both knots",
              "mapping": "Linear between (0,0), (2,2*a), (4,4*b). Extend as b*x beyond 4. "
                         "Both slopes and the middle slope 2*b-a are positive. Ratio bounded by knot scales.",
              "training_objective": "Mean training image AbsRel plus 0.05*((a-.94)^2+(b-.94)^2). "
                                    "Ties prefer closest to the fixed scale then smaller a,b.",
              "penalty": .05},
    "bootstrap": {"seed": SEED, "draws": DRAWS, "unit": "capture scene", "statistic": "equal-image paired mean"},
    "promotion": {"min_absrel_gain": .00025, "min_winning_outer_folds": 4, "max_rmse_increase_m_vs094": .001,
                  "max_delta1_drop_fraction_vs094": .001, "max_raw_regression_p95_increase": .002,
                  "rule": "Both 0.94 and 0.97 must be beaten by >=0.00025 on mean AbsRel, with >=4 wins by fold mean "
                          "and scene interval upper <0. Relative to 0.94, require fewer images regressing from raw, "
                          "p95 regression increase <=0.002, RMSE increase <=0.001m and delta1 drop <=0.001. "
                          "Explore one passing candidate with lowest mean AbsRel, favor switch within 0.0002.",
                  "holdout": "If promoted, refit using all 240, freeze a single model, then score once on 30 earlier-report scenes."},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_prediction(entry, cache_root):
    path = cache_root / entry["path"]
    blob = path.read_bytes()
    i = int(entry["matlab_id"])
    if ("test654" in str(path).lower() or path.name != f"nyu_{i-1:04d}.npy"
            or hashlib.sha256(blob).hexdigest() != entry["sha256"]):
        raise ValueError(f"Unexpected CPU cache identity for {i}")
    depth = np.load(io.BytesIO(blob), allow_pickle=False)
    if depth.shape != (480, 640) or depth.dtype != np.float32 or not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError(f"Invalid native CPU map {i}")
    return depth


def descriptors(depth):
    p10, mid, p90 = np.percentile(depth, (10, 50, 90))
    return np.array([np.log(mid), (p90 - p10) / mid])


def check_inputs(evidence, old, data, output):
    p = evidence / "nyu_dev_optimization_v1"
    split = read_rows(p / "split.csv")
    dev = set(map(int, loadmat(old / "data/nyu/splits.mat", variable_names=["trainNdxs"])["trainNdxs"].ravel()))
    if len(dev) != 795 or len(split) != 795 or set(int(r["matlab_id"]) for r in split) != dev:
        raise ValueError("Unexpected official development split")
    official, _ = scene_groups(data, dev)
    initial = set(read_json(evidence / "nyu_dev_60x60_v1/tune_ids.json"))
    excluded = {official[i]["scene"] for i in initial}
    chosen = {int(r["matlab_id"]): dict(r, prior_tuning_image=int(r["matlab_id"]) in initial,
                                      prior_tuning_scene=r["scene"] in excluded)
              for r in split if r["role"] in ("cv", "final")}
    folds = defaultdict(set)
    for i, r in chosen.items():
        if any(r[k] != official[i][k] for k in ("scene", "scene_label", "raw_capture_family")):
            raise ValueError(f"HDF5 scene identity mismatch {i}")
        if r["role"] == "cv":
            for k in ("scene", "raw_capture_family"):
                folds[k, r[k]].add(r["fold"])
    if not all(len(x) == 1 for x in folds.values()):
        raise ValueError("Capture scene/family crosses folds")
    cv = {i: r for i, r in chosen.items() if r["role"] == "cv"}
    final = {i: r for i, r in chosen.items() if r["role"] == "final"}
    if (len(cv) != 240 or len(final) != 30 or len(initial) != 60 or not initial <= cv.keys()
            or any(sum(r["fold"] == f for r in cv.values()) != 48 for f in FOLDS)
            or {r["scene"] for r in cv.values()} & {r["scene"] for r in final.values()}):
        raise ValueError("Unexpected frozen fold/holdout design")
    entries = read_rows(p / "development_prediction_manifest.csv")
    cache = {int(r["matlab_id"]): r for r in entries}
    if (len(entries) != 270 or set(cache) != set(chosen)
            or any(r["source"] not in {"nyu_dev_60x60_v1", "nyu_dev_sceneholdout_v1", "new_cpu_fp32"} for r in entries)
            or len({r["path"] for r in entries}) != 270):
        raise ValueError("Cache set not equal to frozen development selection")
    write_rows(output / "split.csv", list(chosen.values()))
    write_rows(output / "prediction_manifest.csv", entries)
    return cv, final, cache


def fit_logistic(x, benefit):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    design = np.column_stack((np.ones(len(x)), (x-center)/scale))
    y = (benefit > 0).astype(float)
    if not y.any() or y.all():
        raise ValueError("Training needs both switch labels")

    def objective(w):
        logits = design @ w
        gradient = design.T @ (expit(logits) - y) / len(y)
        gradient[1:] += .1*w[1:]
        loss = np.mean(np.logaddexp(0, logits) - y*logits) + .05*np.dot(w[1:],w[1:])
        return loss, gradient

    model = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14})
    if not model.success:
        raise ValueError(f"Logistic fit failed: {model.message}")
    return dict(center=center.tolist(), sd=scale.tolist(), weights=model.x.tolist())


def probabilities(model, x):
    normalized = (x-np.array(model["center"]))/np.array(model["sd"])
    return expit(model["weights"][0] + normalized @ np.array(model["weights"][1:]))


def switch_fit(train, x, gains, fold, raw_absrel):
    inner = np.empty(len(train))
    for held in sorted(set(fold[train])):
        test = fold[train] == held
        model = fit_logistic(x[train[~test]], gains[train[~test]])
        inner[test] = probabilities(model, x[train[test]])
    candidates = {t: float(np.mean(raw_absrel[train] - (inner >= t)*gains[train])) for t in THRESHOLDS}
    chosen = min(candidates, key=lambda t: (candidates[t], abs(t-.5), t))
    return {**fit_logistic(x[train], gains[train]), "threshold": chosen,
            "inner_threshold_absrel": candidates, "training_images": int(len(train))}


def crop_vectors(raw, truth):
    y0,y1,x0,x1 = CROP
    truth = truth[y0:y1,x0:x1].astype(np.float64)
    valid = np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH)
    return raw[y0:y1,x0:x1][valid].astype(np.float64), truth[valid]


def bin_rows(meta, raw, gt, predictions):
    rows = []
    for grouping, z in (("gt", gt), ("prediction", raw)):
        for band, mask in zip(BANDS, (z < 2, (z >= 2) & (z < 4), z >= 4), strict=True):
            n = int(mask.sum())
            if not n:
                continue
            for method, p in predictions.items():
                e = (np.clip(p[mask], MIN_DEPTH, MAX_DEPTH) - gt[mask])/gt[mask]
                rows.append(dict(**meta, grouping=grouping, band=band, method=method,
                                 pixels=n, signed_rel=float(e.mean()), absrel=float(np.abs(e).mean())))
    return rows


def meta_of(r):
    return {k: r[k] for k in ("matlab_id", "fold", "scene", "prior_tuning_scene")}


def baseline(data, cv, cache, cache_root, opt):
    by_key = {(int(r["matlab_id"]), r["method"]): r for r in read_rows(opt / "cv_per_image.csv")}
    old_features = {int(r["matlab_id"]): r for r in read_rows(opt / "cv_training_inputs.csv")}
    affine = read_json(opt / "cv_summary.json")["fold_models"]
    rows, bands, feats = [], [], []
    discrepancies = {m: {k: 0.0 for k in METRICS} for m in ("raw", "fixed094", "affine")}
    for i, r in cv.items():
        raw = open_prediction(cache[i], cache_root)
        truth = data["depths"][i-1].T
        x, gt = crop_vectors(raw, truth)
        model = affine[r["fold"]]["affine"]
        f64 = raw.astype(np.float64)
        predictions = {m: a*f64 for m,a in SCALES.items()}
        predictions["affine"] = model["a"]*f64 + model["b"]
        for method, p in predictions.items():
            metrics = evaluate_image(p, truth)
            if method in discrepancies:
                ref = by_key[i, method]
                for k in METRICS:
                    d = abs(float(ref[k]) - metrics[k])
                    discrepancies[method][k] = max(discrepancies[method][k], d)
                    if d > 1e-12:
                        raise ValueError(f"Prior {method} mismatch {i} {k}: {d}")
                if any(int(ref[k]) != metrics[k] for k in ("valid_pixels", "pred_clipped_low", "pred_clipped_high")):
                    raise ValueError(f"Prior valid/clipped pixels differ {i}")
            rows.append(dict(**meta_of(r), method=method, **metrics, switch_on="", probability=""))
        bands.extend(bin_rows(meta_of(r), x, gt, {"raw": x, "fixed094": .94*x,
                                                  "affine": model["a"]*x + model["b"]}))
        features = descriptors(raw)
        np.testing.assert_allclose(features, [float(old_features[i][k]) for k in (
            "feature_log_median", "feature_relative_span")], rtol=0, atol=1e-12)
        feats.append(features)
    return rows, bands, np.asarray(feats), discrepancies


def labels(rows, cv):
    by = {(int(r["matlab_id"]), r["method"]): r for r in rows}
    raw = np.array([by[i,"raw"]["absrel"] for i in cv])
    gain = raw-np.array([by[i,"fixed094"]["absrel"] for i in cv])
    return by, raw, gain


def score_switch(cv, baseline_rows, x):
    by, raw, gain = labels(baseline_rows, cv)
    ids = list(cv)
    fold = np.array([cv[i]["fold"] for i in ids])
    details, models, rows = [], {}, []
    for f in FOLDS:
        train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        model = switch_fit(train, x, gain, fold, raw)
        models[f] = model
        for n, p in zip(test, probabilities(model, x[test]), strict=True):
            i = ids[n]
            on = bool(p >= model["threshold"])
            useful = bool(gain[n] > 0)
            details.append(dict(**meta_of(cv[i]), feature_log_median=x[n,0], feature_relative_span=x[n,1],
                gain_094_vs_raw=gain[n], switch_probability=p, threshold=model["threshold"],
                on=on, oracle_on=useful, harmful_avoided=not on and gain[n]<0,
                missed_gain=not on and useful, harmful_scaled=on and gain[n]<0))
            for method, choice in (("switch",on), ("oracle",useful)):
                item = by[i,"fixed094" if choice else "raw"]
                rows.append({**item, "method":method, "switch_on":choice, "probability":p if method=="switch" else ""})
    return rows, details, models


def group_bands(rows):
    output = []
    for scope in ("all", "exclude_tune_scenes", *FOLDS):
        groups = defaultdict(list)
        for r in rows:
            if scope == "all" or (scope == "exclude_tune_scenes" and not r["prior_tuning_scene"]) or scope == r["fold"]:
                groups[r["grouping"],r["band"],r["method"]].append(r)
        for (grouping,band,method), rs in sorted(groups.items()):
            scenes = defaultdict(list)
            for r in rs:
                scenes[r["scene"]].append(r)
            pixels = sum(r["pixels"] for r in rs)
            largest, members = max(sorted(scenes.items()), key=lambda z:sum(r["pixels"] for r in z[1]))
            remaining = [r for r in rs if r["scene"] != largest]
            output.append(dict(scope=scope,grouping=grouping,band=band,method=method,
                images=len(rs),scenes=len(scenes),pixels=pixels,
                signed_rel=mean(r["signed_rel"] for r in rs),absrel=mean(r["absrel"] for r in rs),
                pixel_weighted_signed=sum(r["signed_rel"]*r["pixels"] for r in rs)/pixels,
                scene_equal_signed=mean(mean(r["signed_rel"] for r in g) for g in scenes.values()),
                largest_scene=largest,largest_scene_pixel_fraction=sum(r["pixels"] for r in members)/pixels,
                signed_without_largest_scene=mean(r["signed_rel"] for r in remaining) if remaining else ""))
    return output


def trigger(rows):
    policy = PLAN["curve_trigger"]
    base = {(r["scope"],r["band"]):r for r in rows if r["method"]=="raw" and r["grouping"]=="prediction"}
    folds = {}
    for f in FOLDS:
        bands = [base.get((f,b)) for b in BANDS]
        support = all(r and r["images"]>=policy["min_images_each_band_per_fold"]
                      and r["scenes"]>=policy["min_scenes_each_band_per_fold"]
                      and r["pixels"]>=policy["min_pixels_each_band_per_fold"] for r in bands)
        folds[f] = dict(support=bool(support),
            contrast=bands[2]["signed_rel"]-bands[0]["signed_rel"] if bands[0] and bands[2] else 0,
            scene_equal_contrast=bands[2]["scene_equal_signed"]-bands[0]["scene_equal_signed"] if bands[0] and bands[2] else 0)
    signs = [np.sign(r["contrast"]) for r in folds.values()]
    aligned = signs[0] != 0 and all(s==signs[0] for s in signs)
    passed = (all(r["support"] for r in folds.values()) and aligned
              and sum(abs(r["contrast"])>=policy["min_abs_near_far_bias_contrast"] for r in folds.values())>=policy["min_consistent_folds"]
              and all(np.sign(r["scene_equal_contrast"])==signs[0] for r in folds.values()))
    return {"passed":bool(passed),"folds":folds}


def curve_basis(x):
    near = np.where(x < 2, x, np.maximum(4-x,0))
    return near, x-near


def curve_params(costs, indices):
    objectives = costs[indices].mean(axis=0) + .05*np.sum((np.array(CURVES)-.94)**2,axis=1)
    k = min(range(len(CURVES)),key=lambda j:(objectives[j],sum(abs(s-.94) for s in CURVES[j]),CURVES[j]))
    return {"near_scale":CURVES[k][0],"far_scale":CURVES[k][1],"training_objective":float(objectives[k]),
            "training_images":len(indices)}


def score_curve(data, cv, cache, cache_root):
    losses, bands, rows = [], [], []
    for i in cv:
        raw = open_prediction(cache[i],cache_root)
        x, gt = crop_vectors(raw, data["depths"][i-1].T)
        near, far = curve_basis(x)
        weights = 1/gt
        buf = np.empty_like(gt)
        values = []
        for a in KNOT_SCALES:
            part = a*near
            for b in KNOT_SCALES:
                np.multiply(far, b, out=buf)
                buf += part
                np.clip(buf, MIN_DEPTH, MAX_DEPTH, out=buf)
                buf -= gt
                np.abs(buf,out=buf)
                buf *= weights
                values.append(buf.mean())
        losses.append(values)
    costs = np.array(losses)
    models = {f: curve_params(costs,[j for j,r in enumerate(cv.values()) if r["fold"]!=f]) for f in FOLDS}
    for i,r in cv.items():
        raw = open_prediction(cache[i],cache_root)
        truth = data["depths"][i-1].T
        model = models[r["fold"]]
        near,far = curve_basis(raw.astype(np.float64))
        transformed = near*model["near_scale"] + far*model["far_scale"]
        rows.append(dict(**meta_of(r),method="curve",**evaluate_image(transformed,truth),switch_on="",probability=""))
        x,gt = crop_vectors(raw,truth)
        p,q = curve_basis(x)
        bands.extend(bin_rows(meta_of(r),x,gt,{"curve":model["near_scale"]*p + model["far_scale"]*q}))
    return rows,bands,models,costs


def paired(values, scenes, better_high=False, interval=True):
    oriented = [-d for d in values] if better_high else values
    harm = [d for d in oriented if d>0]
    lo,hi = "",""
    if interval:
        by_scene=defaultdict(list)
        for d,s in zip(values,scenes,strict=True):
            by_scene[s].append(d)
        groups=[by_scene[s] for s in sorted(by_scene)]
        sums=np.array([sum(g) for g in groups])
        counts=np.array([len(g) for g in groups])
        sample=np.random.default_rng(SEED).integers(len(groups),size=(DRAWS,len(groups)))
        lo,hi=np.quantile(sums[sample].sum(1)/counts[sample].sum(1),[.025,.975]).tolist()
    return dict(mean=mean(values), median=median(values), wins=sum(d<0 for d in oriented), losses=len(harm),
        ties=sum(d==0 for d in oriented), loss_mean=mean(harm) if harm else 0,
        loss_p95=float(np.quantile(harm,.95)) if harm else 0, loss_max=max(harm,default=0), ci_lo=lo,ci_hi=hi)


def scopes(rows):
    return {"all":rows, "exclude_tune_scenes":[r for r in rows if not r["prior_tuning_scene"]],
            **{f:[r for r in rows if r["fold"]==f] for f in FOLDS}}


def summarize(rows, methods):
    means,pairs,scene_rows = [],[],[]
    for scope, selected in scopes(rows).items():
        if not selected:
            continue
        by={(int(r["matlab_id"]),r["method"]):r for r in selected}
        ids=sorted({int(r["matlab_id"]) for r in selected})
        for method in methods:
            subset=[by[i,method] for i in ids]
            rate=mean([r["switch_on"] for r in subset]) if method in ("switch","oracle") else ""
            means.append(dict(scope=scope,method=method,images=len(ids),enabled_fraction=rate,
                              **{m:mean(r[m] for r in subset) for m in METRICS}))
            for ref in ("raw","fixed094","fixed097","affine"):
                if ref==method or (ids[0],ref) not in by:
                    continue
                scenes=[r["scene"] for r in subset]
                for k in METRICS:
                    d=[by[i,method][k]-by[i,ref][k] for i in ids]
                    pairs.append(dict(scope=scope,method=method,reference=ref,metric=k,images=len(ids),
                       **paired(d,scenes,better_high=k=="delta1",interval=scope in ("all","exclude_tune_scenes"))))
                    if scope=="all":
                        groups=defaultdict(list)
                        for s,v in zip(scenes,d,strict=True):
                            groups[s].append(v)
                        scene_rows.extend(dict(scene=s,method=method,reference=ref,metric=k,
                            images=len(v),delta_mean=mean(v)) for s,v in sorted(groups.items()))
    return means,pairs,scene_rows


def gates(m, means, pairs, validate_folds):
    y={(r["scope"],r["method"]):r for r in means}
    p={(r["scope"],r["method"],r["reference"],r["metric"]):r for r in pairs}
    raw=p["all",m,"raw","absrel"]
    fixed=p["all","fixed094","raw","absrel"]
    g={}
    for ref in ("fixed094","fixed097"):
        r=p["all",m,ref,"absrel"]
        g[f"mean_vs_{ref}"]=r["mean"]<=-.00025
        g[f"interval_vs_{ref}"]=r["ci_hi"]<0
        if validate_folds:
            g[f"folds_vs_{ref}"]=sum(p[f,m,ref,"absrel"]["mean"]<0 for f in FOLDS)>=4
    g.update(rmse=y["all",m]["rmse"]-y["all","fixed094"]["rmse"]<=.001,
             delta1=y["all","fixed094"]["delta1"]-y["all",m]["delta1"]<=.001,
             fewer_raw_losses=raw["losses"]<fixed["losses"],
             raw_tail=raw["loss_p95"]-fixed["loss_p95"]<=.002)
    return g


def summarize_switch(decisions):
    output = []
    for scope,rows in scopes(decisions).items():
        output.append(dict(scope=scope,images=len(rows),on=sum(r["on"] for r in rows),
            oracle_on=sum(r["oracle_on"] for r in rows),correct=sum(r["on"]==r["oracle_on"] for r in rows),
            harmful_avoided=sum(r["harmful_avoided"] for r in rows),missed_gain=sum(r["missed_gain"] for r in rows),
            harmful_scaled=sum(r["harmful_scaled"] for r in rows),
            total_missed_absrel=sum(r["gain_094_vs_raw"] for r in rows if r["missed_gain"]),
            total_avoided_absrel=-sum(r["gain_094_vs_raw"] for r in rows if r["harmful_avoided"])))
    return output


def within_image_bands(bands):
    d=defaultdict(dict)
    for r in bands:
        if r["method"] in ("raw","fixed094") and r["band"] in ("near","far"):
            d[r["grouping"],r["method"],int(r["matlab_id"])][r["band"]]=r
    output=[]
    for (grouping,method,i),arms in d.items():
        if len(arms)==2:
            row=arms["near"]
            output.append(dict(**meta_of(row),grouping=grouping,method=method,
                far_minus_near_signed=arms["far"]["signed_rel"]-row["signed_rel"]))
    return output


def final_once(data, final, cache, cache_root, winner, fitted, output):
    rows=[]
    for i,r in final.items():
        raw=open_prediction(cache[i],cache_root)
        truth=data["depths"][i-1].T
        v=raw.astype(np.float64)
        preds={name:(scale*v,"","") for name,scale in SCALES.items()}
        if winner=="switch":
            p=float(probabilities(fitted,descriptors(raw)))
            on=p>=fitted["threshold"]
            preds[winner]=(.94*v if on else v,on,p)
        else:
            near,far=curve_basis(v)
            preds[winner]=(fitted["near_scale"]*near+fitted["far_scale"]*far,"","")
        for name,(p,on,prob) in preds.items():
            rows.append(dict(**meta_of(r),method=name,**evaluate_image(p,truth),switch_on=on,probability=prob))
    means,pairs,scenes=summarize(rows,(*SCALES,winner))
    for name,val in (("final_per_image",rows),("final_metrics",means),("final_paired",pairs),("final_per_scene",scenes)):
        write_rows(output / f"{name}.csv",val)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-clone",type=Path,default=OLD)
    parser.add_argument("--evidence",type=Path,default=EVIDENCE)
    parser.add_argument("--cache-root",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    opt=args.evidence/"nyu_dev_optimization_v1"
    input_paths=(opt/"split.csv",opt/"development_prediction_manifest.csv",opt/"cv_per_image.csv",
                 opt/"cv_training_inputs.csv",opt/"cv_summary.json",args.evidence/"nyu_dev_60x60_v1"/"tune_ids.json")
    write_json(out/"frozen_config.json",dict(**PLAN, inputs={p.name:digest(p) for p in input_paths}))
    start=perf_counter()
    with h5py.File(args.old_clone/"data/nyu/nyu_depth_v2_labeled.mat","r") as data:
        cv,final,cache=check_inputs(args.evidence,args.old_clone,data,out)
        rows,bands,x,deviations=baseline(data,cv,cache,args.cache_root,opt)
        write_json(out/"baseline_verification.json",deviations)
        switch,decisions,models=score_switch(cv,rows,x)
        rows.extend(switch)
        gate=trigger(group_bands(bands))
        write_json(out/"curve_gate.json",gate)
        print("A/B and affine match; curve trigger:",gate,flush=True)
        candidates=["switch"]
        costs=None
        if gate["passed"]:
            curve,segments,curve_models,costs=score_curve(data,cv,cache,args.cache_root)
            rows.extend(curve)
            bands.extend(segments)
            models={f:{"switch":models[f],"curve":curve_models[f]} for f in FOLDS}
            candidates.append("curve")
        else:
            models={f:{"switch":models[f]} for f in FOLDS}
        write_json(out/"fold_models.json",models)
        means,pairs,scenes=summarize(rows,(*SCALES,"switch","oracle","affine",*candidates[1:]))
        admitted={m:gates(m,means,pairs,True) for m in candidates}
        eligible=[m for m in candidates if all(admitted[m].values())]
        winner=None
        fit=None
        for name,val in (("per_image",rows),("method_comparison",means),("paired",pairs),("per_scene",scenes),
                         ("switch_decisions",decisions),("switch_summary",summarize_switch(decisions)),
                         ("distance_per_image",bands),("distance_summary",group_bands(bands)),
                         ("near_far_within_image",within_image_bands(bands))):
            write_rows(out/f"{name}.csv",val)
        if eligible:
            averages={r["method"]:r["absrel"] for r in means if r["scope"]=="all"}
            winner=next(m for m in eligible if averages[m]<=min(averages[n] for n in eligible)+.0002)
            if winner=="switch":
                _,raw,gain=labels(rows,cv)
                fit=switch_fit(np.arange(len(cv)),x,gain,np.array([r["fold"] for r in cv.values()]),raw)
            else:
                fit=curve_params(costs,list(range(len(cv))))
        write_json(out/"selection.json",dict(eligible=eligible,guards=admitted,winner=winner,fit=fit))
        if winner:
            final_once(data,final,cache,args.cache_root,winner,fit,out)
    write_json(out/"run_summary.json",dict(cv_images=len(cv),cv_scenes=len({r["scene"] for r in cv.values()}),
        tune_scene_exclusion_images=sum(r["prior_tuning_scene"] for r in cv.values()),
        tune_scene_exclusion_scenes=len({r["scene"] for r in cv.values() if r["prior_tuning_scene"]}),
        cv_prediction_hashes_verified=240,final_scored=30 if winner else 0,
        newly_inferred=0,curve_run=gate["passed"],seconds=perf_counter()-start))
    print(f"Done in {perf_counter()-start:.2f}s. Promoted: {winner}.",flush=True)


if __name__=="__main__":
    main()

