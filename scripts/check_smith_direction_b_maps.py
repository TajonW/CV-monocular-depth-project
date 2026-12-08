"""Recompute development image and distance scores directly from the cached maps."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


def table(path):
    with path.open(newline="",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def whole(prediction, truth):
    p = np.maximum(.001,np.minimum(10,prediction))
    residual = p-truth
    ratio = p/truth
    return np.mean(np.abs(residual)/truth),np.sqrt(np.mean(residual*residual)),np.mean((ratio>.8)&(ratio<1.25))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    parser.add_argument("--old-clone",type=Path,required=True)
    parser.add_argument("--cache-root",type=Path,required=True)
    parser.add_argument("--receipt",type=Path)
    a=parser.parse_args()
    split={int(r["matlab_id"]):r for r in table(a.run/"split.csv") if r["role"]=="cv"}
    dev=loadmat(a.old_clone/"data/nyu/splits.mat",variable_names=["trainNdxs"])
    if not split.keys()<=set(map(int,dev["trainNdxs"].ravel())) or len(split)!=240:
        raise ValueError("Unexpected official development IDs")
    paths={int(r["matlab_id"]):r for r in table(a.run/"prediction_manifest.csv")}
    per_image={(int(r["matlab_id"]),r["method"]):r for r in table(a.run/"per_image.csv")}
    segments=defaultdict(list)
    for r in table(a.run/"distance_per_image.csv"):
        segments[int(r["matlab_id"])].append(r)
    curves=json.loads((a.run/"fold_models.json").read_text())
    affine=json.loads((a.evidence/"nyu_dev_optimization_v1/cv_summary.json").read_text())["fold_models"]
    whole_rows,bin_rows,worst=0,0,0.0
    with h5py.File(a.old_clone/"data/nyu/nyu_depth_v2_labeled.mat","r") as data:
        for i,r in split.items():
            path=a.cache_root/paths[i]["path"]
            if "test654" in str(path).lower():
                raise ValueError("Unexpected test cache")
            blob=path.read_bytes()
            assert hashlib.sha256(blob).hexdigest()==paths[i]["sha256"]
            raw=np.load(io.BytesIO(blob),allow_pickle=False)
            assert raw.shape==(480,640) and raw.dtype==np.float32 and np.isfinite(raw).all()
            gt=np.asarray(data["depths"][i-1][41:601,45:471],dtype=np.float64).T
            mask=np.isfinite(gt)&(gt>.001)&(gt<10)
            x=raw[45:471,41:601][mask].astype(float)
            gt=gt[mask]
            model=affine[r["fold"]]["affine"]
            maps={"raw":x,"fixed094":.94*x,"fixed097":.97*x,"affine":model["a"]*x+model["b"]}
            if "curve" in curves[r["fold"]]:
                c=curves[r["fold"]]["curve"]
                near,far=c["near_scale"],c["far_scale"]
                assert min(near,far,2*far-near)>0
                maps["curve"]=np.where(x>4,far*x,np.interp(x,[0,2,4],[0,2*near,4*far]))
            for name,pred in maps.items():
                rec=per_image[i,name]
                observed=whole(pred,gt)
                target=[float(rec[k]) for k in ("absrel","rmse","delta1")]
                np.testing.assert_allclose(observed,target,atol=1e-11,rtol=0)
                assert int(rec["valid_pixels"])==len(x)
                worst=max(worst,max(abs(a-b) for a,b in zip(observed,target,strict=True)))
                whole_rows+=1
            for record in segments[i]:
                z=gt if record["grouping"]=="gt" else x
                band=np.digitize(z,[2,4])==("near","middle","far").index(record["band"])
                v=maps[record["method"]][band]
                t=gt[band]
                err=(np.maximum(.001,np.minimum(10,v))-t)/t
                target=(float(record["signed_rel"]),float(record["absrel"]))
                np.testing.assert_allclose((err.mean(),np.abs(err).mean()),target,atol=1e-11,rtol=0)
                assert int(record["pixels"])==int(band.sum())
                worst=max(worst,abs(err.mean()-target[0]),abs(np.abs(err).mean()-target[1]))
                bin_rows+=1
    result=dict(status="passed",cv_maps=len(split),whole_rows=whole_rows,distance_rows=bin_rows,
                max_abs_discrepancy=worst,source_hashes_match=True,raw_interpolation_verified=True)
    if a.receipt:
        with a.receipt.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

