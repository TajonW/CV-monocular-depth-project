"""Independently audit the sealed development CSV results."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.special import expit


METRICS = ("absrel", "rmse", "delta1")
FOLDS = tuple(str(i) for i in range(5))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(newline="",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def check(condition, text):
    if not condition:
        raise ValueError(text)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)


def summarize(deltas, scenes, seed, draws, high=False, use_interval=False):
    points = [(-d if high else d) for d in deltas]
    tail = [d for d in points if d > 0]
    vals = [mean(deltas), median(deltas), sum(d < 0 for d in points),
            len(tail), sum(d == 0 for d in points), mean(tail) if tail else 0,
            np.quantile(tail,.95) if tail else 0, max(tail,default=0)]
    if use_interval:
        group = defaultdict(list)
        for s,d in zip(scenes,deltas,strict=True):
            group[s].append(d)
        pairs = [(sum(group[s]),len(group[s])) for s in sorted(group)]
        n = len(pairs)
        a,b = np.asarray(pairs).T
        rng = np.random.Generator(np.random.PCG64(seed))
        sample = rng.integers(n,size=(draws,n))
        distribution = np.sort(np.take(a,sample).sum(axis=1)/np.take(b,sample).sum(axis=1))
        vals.extend(np.interp(np.array([.025,.975])*(draws-1),np.arange(draws),distribution))
    return vals


def input_verification(run, evidence, cfg):
    opt=evidence/"nyu_dev_optimization_v1"
    previous=opt/"split.csv"
    for name,value in cfg["inputs"].items():
        p=(evidence/"nyu_dev_60x60_v1"/name) if name=="tune_ids.json" else opt/name
        check(hashlib.sha256(p.read_bytes()).hexdigest()==value,f"Changed input {name}")
    prior={int(r["matlab_id"]):r for r in rows(previous)}
    chosen={i:r for i,r in prior.items() if r["role"] in ("cv","final")}
    split={int(r["matlab_id"]):r for r in rows(run/"split.csv")}
    prior_cache=rows(opt/"development_prediction_manifest.csv")
    cache={int(r["matlab_id"]):r for r in prior_cache}
    check(len(split)==len(cache)==len(chosen)==270 and split.keys()==cache.keys()==chosen.keys(),
          "Selected manifest changed")
    replay_manifest=run/"prediction_manifest.csv"
    if replay_manifest.is_file():
        check(rows(replay_manifest)==prior_cache,"Replayed manifest differs from the published manifest")
    tune=set(read(evidence/"nyu_dev_60x60_v1/tune_ids.json"))
    tune_scenes={prior[i]["scene"] for i in tune}
    folds=defaultdict(set)
    for i,r in split.items():
        check(all(r[k]==v for k,v in chosen[i].items())
              and (r["prior_tuning_scene"]=="True")== (r["scene"] in tune_scenes)
              and (r["prior_tuning_image"]=="True")== (i in tune),f"Split disagreement {i}")
        check(cache[i]["path"].endswith(f"nyu_{i-1:04d}.npy") and "test654" not in cache[i]["path"],
              f"Nondevelopment cache entry {i}")
        if r["role"]=="cv":
            for key in ("scene","raw_capture_family"):
                folds[key,r[key]].add(r["fold"])
    check(all(len(g)==1 for g in folds.values()),"Same scene crosses folds")
    cv={i:r for i,r in split.items() if r["role"]=="cv"}
    check(len(cv)==240 and all(sum(r["fold"]==f for r in cv.values())==48 for f in FOLDS)
          and len(tune)==60 and len({r["scene"] for r in cv.values()})==218, "Unexpected CV coverage")
    return cv,split,opt


def switch_verification(run, cv, predictions, cfg):
    decisions=rows(run/"switch_decisions.csv")
    by_id={int(r["matlab_id"]):r for r in decisions}
    check(len(decisions)==len(by_id)==240 and by_id.keys()==cv.keys(), "Invalid switch ID coverage")
    models=read(run/"fold_models.json")
    for f in FOLDS:
        train=[r for r in decisions if r["fold"]!=f]
        features=np.array([[float(r["feature_log_median"]),float(r["feature_relative_span"])] for r in train])
        labels=np.array([float(r["gain_094_vs_raw"])>0 for r in train])
        model=models[f]["switch"]
        close(model["center"],features.mean(0))
        close(model["sd"],features.std(0))
        x=np.column_stack((np.ones(len(train)),(features-features.mean(0))/features.std(0)))
        weights=np.array(model["weights"])
        grad=x.T@(expit(x@weights)-labels)/len(x)+.1*np.r_[0,weights[1:]]
        check(np.max(np.abs(grad))<1e-7 and model["training_images"]==192,"Training-fold fit is inconsistent")
        risk={float(t):v for t,v in model["inner_threshold_absrel"].items()}
        check(sorted(risk)==cfg["switch"]["threshold_grid"]
              and min(risk,key=lambda t:(risk[t],abs(t-.5),t))==model["threshold"], "Threshold selection differs")
    for i,r in by_id.items():
        check(all(r[k]==cv[i][k] for k in ("scene","fold","prior_tuning_scene")), "Switch metadata differs")
        arms=predictions[i]
        gain=float(arms["raw"]["absrel"])-float(arms["fixed094"]["absrel"])
        close(gain,float(r["gain_094_vs_raw"]))
        model=models[r["fold"]]["switch"]
        feat=np.array([float(r["feature_log_median"]),float(r["feature_relative_span"])])
        p=expit(model["weights"][0]+((feat-model["center"])/model["sd"])@np.array(model["weights"][1:]))
        close(p,float(r["switch_probability"]))
        choice=bool(p>=model["threshold"])
        flags=[choice,gain>0,not choice and gain<0,not choice and gain>0,choice and gain<0]
        check(flags==[r[k]=="True" for k in ("on","oracle_on","harmful_avoided","missed_gain","harmful_scaled")],
              "Switch labels differ from paired rows")
        for method,on in (("switch",choice),("oracle",gain>0)):
            ref=arms["fixed094" if on else "raw"]
            check(arms[method]["switch_on"]==str(on) and all(arms[method][k]==ref[k] for k in METRICS),
                  f"Wrong selected scale for {i} {method}")

    for rec in rows(run/"switch_summary.csv"):
        tag=rec["scope"]
        sample=[r for r in decisions if (tag=="all" or r["fold"]==tag or
                                         tag=="exclude_tune_scenes" and r["prior_tuning_scene"]=="False")]
        computed={"images":len(sample),"on":sum(r["on"]=="True" for r in sample),
                  "oracle_on":sum(r["oracle_on"]=="True" for r in sample),
                  "correct":sum(r["on"]==r["oracle_on"] for r in sample)}
        for k in ("harmful_avoided","missed_gain","harmful_scaled"):
            computed[k]=sum(r[k]=="True" for r in sample)
        for k,v in computed.items():
            check(v==int(rec[k]),f"Switch summary changed: {tag} {k}")
        close([-sum(float(r["gain_094_vs_raw"]) for r in sample if r["harmful_avoided"]=="True"),
                 sum(float(r["gain_094_vs_raw"]) for r in sample if r["missed_gain"]=="True")],
              [float(rec["total_avoided_absrel"]),float(rec["total_missed_absrel"])])


def comparison_verification(run, stage, split, methods, cfg):
    prefix="final_" if stage=="final" else ""
    images=defaultdict(dict)
    for r in rows(run/f"{prefix}per_image.csv"):
        i,m=int(r["matlab_id"]),r["method"]
        check(i in split and r["scene"]==split[i]["scene"] and r["fold"]==split[i]["fold"]
              and m not in images[i], "Duplicate or misaligned score")
        images[i][m]=r
    check(images.keys()==split.keys() and all(set(v)==methods for v in images.values()),"Missing score rows")
    for i,r in images.items():
        check(len({a["valid_pixels"] for a in r.values()})==1 and int(r["raw"]["valid_pixels"])>0,
              f"Mask mismatch at {i}")
    levels={"all":sorted(images),
            "exclude_tune_scenes":[i for i in sorted(images) if split[i]["prior_tuning_scene"]=="False"],
            **{f:[i for i in sorted(images) if split[i]["fold"]==f] for f in FOLDS}}
    averages=rows(run/("final_metrics.csv" if prefix else "method_comparison.csv"))
    expected={(s,m) for s,ids in levels.items() if ids for m in methods}
    check({(r["scope"],r["method"]) for r in averages}==expected and len(averages)==len(expected),
          "Incorrect aggregate coverage")
    for r in averages:
        ids=levels[r["scope"]]
        m=r["method"]
        check(len(ids)==int(r["images"]),"Summary count differs")
        close([mean(float(images[i][m][k]) for i in ids) for k in METRICS],[float(r[k]) for k in METRICS])
        if m in ("oracle","switch"):
            close(mean(images[i][m]["switch_on"]=="True" for i in ids),float(r["enabled_fraction"]))
    paired=rows(run/f"{prefix}paired.csv")
    scene_path=run/f"{prefix}per_scene.csv"
    scene_rows=None
    if scene_path.is_file():
        scene_rows={(r["method"],r["reference"],r["metric"],r["scene"]):r for r in rows(scene_path)}
    boot=cfg["bootstrap"]
    observed_scene_rows=0
    for r in paired:
        ids=levels[r["scope"]]
        m,ref,metric=(r[k] for k in ("method","reference","metric"))
        d=[float(images[i][m][metric])-float(images[i][ref][metric]) for i in ids]
        scenes=[split[i]["scene"] for i in ids]
        interval=r["scope"] in ("all","exclude_tune_scenes")
        keys=("mean","median","wins","losses","ties","loss_mean","loss_p95","loss_max")
        if interval:
            keys+=("ci_lo","ci_hi")
        close(summarize(d,scenes,boot["seed"],boot["draws"],metric=="delta1",interval),[float(r[k]) for k in keys])
        check(len(d)==int(r["images"]),"Pair count differs")
        if r["scope"]=="all":
            groups=defaultdict(list)
            for s,v in zip(scenes,d,strict=True):
                groups[s].append(v)
            for s,values in groups.items():
                if scene_rows is not None:
                    match=scene_rows[m,ref,metric,s]
                    check(int(match["images"])==len(values),"Scene row count differs")
                    close(mean(values),float(match["delta_mean"]))
                observed_scene_rows+=1
    if scene_rows is not None:
        check(observed_scene_rows==len(scene_rows),"Scene coverage differs")
    return images,{"images":len(images),"score_rows":len(images)*len(methods),
                   "paired_rows":len(paired),"scene_groups_recomputed":observed_scene_rows,
                   "exported_scene_rows_checked":len(scene_rows) if scene_rows is not None else 0}


def distance_verification(run, cv, cfg, curve_ran):
    bands=rows(run/"distance_per_image.csv")
    absolute={}; raw={}
    for r in bands:
        i=int(r["matlab_id"])
        check(all(r[k]==cv[i][k] for k in ("scene","fold","prior_tuning_scene"))
              and int(r["pixels"])>0, f"Bad distance grouping {i}")
        k=tuple(r[n] for n in ("grouping","band","method","matlab_id"))
        check(k not in absolute,"Duplicate distance score")
        absolute[k]=int(r["pixels"])
        if r["method"]=="raw":
            raw[r["grouping"],r["band"],r["matlab_id"]]=r
    check(set(r["method"] for r in bands)==({"raw","fixed094","affine","curve"} if curve_ran else {"raw","fixed094","affine"}),
          "Direction-related scored methods differ")
    for (group,band,method,i),n in absolute.items():
        check(n==int(raw[group,band,i]["pixels"]),"Changed bin membership across methods")
    index={}
    summary=rows(run/"distance_summary.csv")
    for r in summary:
        scope=r["scope"]
        members=[b for b in bands if all(b[k]==r[k] for k in ("grouping","band","method"))
            and (scope=="all" or b["fold"]==scope or scope=="exclude_tune_scenes" and b["prior_tuning_scene"]=="False")]
        scenes=defaultdict(list)
        for b in members:
            scenes[b["scene"]].append(b)
        pixels=sum(int(b["pixels"]) for b in members)
        check([len(members),len(scenes),pixels]==[int(r[k]) for k in ("images","scenes","pixels")],"Bin count mismatch")
        largest, selected=max(sorted(scenes.items()),key=lambda pair:sum(int(b["pixels"]) for b in pair[1]))
        check(largest==r["largest_scene"],"Largest pixel scene differs")
        close([mean(float(b["signed_rel"]) for b in members),mean(float(b["absrel"]) for b in members),
               mean(mean(float(b["signed_rel"]) for b in group) for group in scenes.values()),
               sum(float(b["signed_rel"])*int(b["pixels"]) for b in members)/pixels,
               sum(int(b["pixels"]) for b in selected)/pixels],
              [float(r[k]) for k in ("signed_rel","absrel","scene_equal_signed","pixel_weighted_signed",
                                     "largest_scene_pixel_fraction")])
        others=[float(b["signed_rel"]) for b in members if b["scene"]!=largest]
        if others:
            close(mean(others),float(r["signed_without_largest_scene"]))
        index[scope,r["grouping"],r["band"],r["method"]]=r
    gate=read(run/"curve_gate.json")
    rule=cfg["curve_trigger"]
    contrasts=[]
    for f in FOLDS:
        b=[index[f,"prediction",band,"raw"] for band in ("near","middle","far")]
        support=all(int(r["images"])>=rule["min_images_each_band_per_fold"]
            and int(r["scenes"])>=rule["min_scenes_each_band_per_fold"]
            and int(r["pixels"])>=rule["min_pixels_each_band_per_fold"] for r in b)
        contrast=float(b[-1]["signed_rel"])-float(b[0]["signed_rel"])
        equal_scene=float(b[-1]["scene_equal_signed"])-float(b[0]["scene_equal_signed"])
        close((contrast,equal_scene),[gate["folds"][f][k] for k in ("contrast","scene_equal_contrast")])
        check(support==gate["folds"][f]["support"],"Curve gate support differs")
        contrasts.append((support,contrast,equal_scene))
    sign=np.sign(contrasts[0][1])
    should=sign!=0 and all(ok and np.sign(d)==np.sign(s)==sign for ok,d,s in contrasts)
    should=should and sum(abs(d)>=rule["min_abs_near_far_bias_contrast"] for _,d,_ in contrasts)>=rule["min_consistent_folds"]
    check(bool(should)==gate["passed"]==curve_ran,"Wrong conclusion from frozen distance trigger")
    return {"distance_rows":len(bands),"distance_summary_rows":len(summary),"curve_trigger":bool(should)}


def promotion_verification(run, methods, cfg):
    average={(r["scope"],r["method"]):r for r in rows(run/"method_comparison.csv")}
    pairs={(r["scope"],r["method"],r["reference"]):r for r in rows(run/"paired.csv") if r["metric"]=="absrel"}
    selected=read(run/"selection.json")
    policy=cfg["promotion"]
    gates={}
    for m in ("switch","curve"):
        if m not in methods:
            continue
        flags={}
        for ref in ("fixed094","fixed097"):
            row=pairs["all",m,ref]
            flags[f"mean_vs_{ref}"]=float(row["mean"])<=-policy["min_absrel_gain"]
            flags[f"interval_vs_{ref}"]=float(row["ci_hi"])<0
            flags[f"folds_vs_{ref}"]=sum(float(pairs[f,m,ref]["mean"])<0 for f in FOLDS)>=policy["min_winning_outer_folds"]
        x,z=average["all",m],average["all","fixed094"]
        r,b=pairs["all",m,"raw"],pairs["all","fixed094","raw"]
        flags.update(rmse=float(x["rmse"])-float(z["rmse"])<=policy["max_rmse_increase_m_vs094"],
            delta1=float(z["delta1"])-float(x["delta1"])<=policy["max_delta1_drop_fraction_vs094"],
            fewer_raw_losses=int(r["losses"])<int(b["losses"]),
            raw_tail=float(r["loss_p95"])-float(b["loss_p95"])<=policy["max_raw_regression_p95_increase"])
        gates[m]=flags
    eligible=[m for m,res in gates.items() if all(res.values())]
    winner=None
    if eligible:
        best=min(float(average["all",m]["absrel"]) for m in eligible)
        winner=next(m for m in eligible if float(average["all",m]["absrel"])<=best+.0002)
    check(gates==selected["guards"] and eligible==selected["eligible"] and selected["winner"]==winner, "Promotion result differs")
    return winner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    run, cfg=args.run, read(args.run/"frozen_config.json")
    cv,split,opt=input_verification(run,args.evidence,cfg)
    status=read(run/"run_summary.json")
    methods={"raw","fixed094","fixed097","affine","switch","oracle"} | ({"curve"} if status["curve_run"] else set())
    predicted, cv_receipt=comparison_verification(run,"cv",cv,methods,cfg)
    previous={(int(r["matlab_id"]),r["method"]):r for r in rows(opt/"cv_per_image.csv")}
    require=0
    for i,arms in predicted.items():
        for m in ("raw","fixed094","affine"):
            ref=previous[i,m]
            close([float(arms[m][k]) for k in METRICS],[float(ref[k]) for k in METRICS])
            check(all(arms[m][k]==ref[k] for k in ("valid_pixels","pred_clipped_low","pred_clipped_high")),
                  "Baseline discrepancy")
            require+=1
    switch_verification(run,cv,predicted,cfg)
    distance=distance_verification(run,cv,cfg,status["curve_run"])
    winner=promotion_verification(run,methods,cfg)
    final={"images":0}
    if winner:
        _,final=comparison_verification(run,"final",{i:r for i,r in split.items() if r["role"]=="final"},
                                      {"raw","fixed094","fixed097",winner},cfg)
    check(final["images"]==status["final_scored"] and winner is not None or
          final["images"]==status["final_scored"]==0 and not (run/"final_per_image.csv").exists(), "Holdout access differs")
    result=dict(status="passed",scope="Independent CSV and decision recomputation",
                previous_baseline_rows=require,cv=cv_receipt,distance=distance,holdout=final,
                selected=winner,scene_exclusion_verified=True)
    if args.receipt:
        with args.receipt.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

