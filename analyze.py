"""Numerical helpers shared by the prefix benchmark audits."""
import csv, hashlib, json
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

def writecsv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(rows)

def finite(values):
    return np.array([float(x) for x in values if x is not None and np.isfinite(x)])

def describe(values):
    x=finite(values)
    if not len(x):return {"n":0,"mean":None,"sd":None,"median":None,"q25":None,"q75":None}
    return {"n":len(x),"mean":float(x.mean()),"sd":float(x.std(ddof=1)) if len(x)>1 else 0.,
            "median":float(np.median(x)),"q25":float(np.quantile(x,.25)),"q75":float(np.quantile(x,.75))}

def holm(values):
    values=np.asarray(values,float);order=np.argsort(values,kind="stable");out=np.empty_like(values)
    running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(values)-rank)*values[i]);out[i]=min(1.,running)
    return out.tolist()

class Study:
    def derive(self,result,rs):
        cfg=result["config"];f=result["fairness"]
        values={k:result[k] for k in ["final_accuracy","final_macro_f1","joint_compliance","delivery_mean",
                "bytes_total","energy_total","byte_violation_rate","energy_violation_rate","selection_jain",
                "honest_rejection","malicious_acceptance","krum_fallbacks","processed_training_examples",
                "optimizer_minibatches","execution_s","elapsed_s","gpu_peak_allocated_bytes",
                "downlink_modeled_bytes","backhaul_modeled_bytes","topology_switches"]}
        values.update(fairness_jain=f["jain"],fairness_mean=f["mean"],fairness_p10=f["p10"],
                      fairness_min=f["minimum"],target_reached=int(result["target_reached"] is not None),
                      target_bytes=result["target_reached"]["bytes"] if result["target_reached"] else None,
                      target_round=result["target_reached"]["round"] if result["target_reached"] else None)
        for key in ["selected","control_bytes","update_bytes","active_endpoints","control_s","local_training_s","aggregation_s"]:
            values[key+"_mean"]=float(np.mean([r[key] for r in rs]))
        latency=describe([r["latency_p95_s"] for r in rs])
        values["conditional_p95_mean_s"]=latency["mean"];values["conditional_latency_defined_windows"]=latency["n"]
        values["service_volume_compliance"]=float(np.mean([r["selected"]>=30 for r in rs]))
        values["delivery_compliance"]=float(np.mean([r["delivery"]>=.9 for r in rs]))
        values["byte_compliance"]=1-result["byte_violation_rate"];values["energy_compliance"]=1-result["energy_violation_rate"]
        values["energy_mean"]=result["energy_total"]/len(rs);values["cloud_updates"]=rs[-1]["cloud_version"]
        values["byte_excess_mean"]=float(np.mean([max(0,r["bytes"]/cfg["budget"]-1) for r in rs]))
        values["byte_excess_max"]=float(max(max(0,r["bytes"]/cfg["budget"]-1) for r in rs))
        values["energy_excess_mean"]=float(np.mean([max(0,r["energy"]/cfg["energy"]-1) for r in rs]))
        values["energy_excess_max"]=float(max(max(0,r["energy"]/cfg["energy"]-1) for r in rs))
        errors=[r["delivery"]-r["predicted_delivery"] for r in rs if r["predicted_delivery"] is not None]
        values["delivery_prediction_bias"]=float(np.mean(errors)) if errors else None
        values["delivery_prediction_mae"]=float(np.mean(np.abs(errors))) if errors else None
        return values
