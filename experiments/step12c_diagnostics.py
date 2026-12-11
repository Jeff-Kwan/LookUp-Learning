"""Read-only MNIST diagnostics for discovery, score mass, interference and removal."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.constructive import CompiledBank, ShallowProgram, initialize
from lcl.constructive_scale import contributions, decide, develop, objective_gains
from lcl.constructive_transactions import Assessment, addition_cost, deletion_scores, recognize_deletion
from lcl.kernels import trace_bank
from lcl.semantic_consolidation import IncrementalConsolidator

from .io import read_gzip_report, write_report
from .step12b_learning import BATCH, Data, RESULTS, _best, _decode, _digest, _rows, cache_scores
from .step12c_geometry import analytical_fit, bounded, decomposition, mass_sensitivity, overlap
from .step12c_learning import CASES, bank, movement, qualities, start, summary


def _width(payload):
    return ShallowProgram.from_payload(payload["active"])


def _case_start(name):
    model, _ = start(CASES[name])
    return IncrementalConsolidator(model,"count").program()


def _read_case(name):
    return _width(read_gzip_report(RESULTS/"step12b"/name/"final.json.gz"))


def anchors(scratch, panel):
    programs={
        "empty":ShallowProgram(784,10),
        "warm-original":_case_start("warm-window16"),
        "overgrown":_case_start("overgrown-ready16"),
        "archived-window":_read_case("count-rotating-window4"),
        "deteriorated-warm":_read_case("count-warm4"),
    }
    if panel=="early":
        checks={"early-window16":("window16",5),"intermediate-window16":("window16",15),
                "early-window64":("window64",5)}
    else:
        checks={"late-window16":("window16",100),"late-window64":("window64",30),
                "warm-readiness":("warm-ready16",15),"post-pruning":("overgrown-ready-delete16",10)}
        programs={}
    for key,(name,epoch) in checks.items():
        programs[key]=_width(read_gzip_report(scratch/name/f"epoch-{epoch:03}.json.gz"))
    return programs


def _fit_blocks(data, ranking, probe, seed_offset):
    ix=data.order(seed_offset)
    ix=ix[~np.isin(ix,np.r_[ranking,probe])]
    return ix[:len(ix)//BATCH*BATCH].reshape(-1,BATCH)


def _winner(s,v,y):
    gain,sign=qualities(s,v,y)
    return _best(s,v,y,"count",gain,sign),gain


def frozen(data,program,*,trials=6,seed=120301,analytic=False,replays=True):
    scores=cache_scores(program,data.train)
    interface=replace(program,modules=())
    manager=IncrementalConsolidator(program,"count")
    ranked,probe=data.rotating[8],data.rotating[9]
    train=_fit_blocks(data,ranked,probe,101)
    labels=data.targets[ranked]
    ranked_x=data.train[ranked].astype(np.uint8)
    probe_x=data.train[probe].astype(np.uint8)
    rng=np.random.default_rng(seed)
    output={"width":program.width,"trial_seed":seed,"rank_original_ids":data.original[ranked].tolist(),
            "probe_original_ids":data.original[probe].tolist(),"trials":[]}
    for trial in range(trials):
        initial=initialize(784,10,16,int(rng.integers(2**63)))
        regular=CompiledBank(initial)
        analytical=regular
        initial_trace=trace_bank(ranked_x,regular.mixer,regular.receiving)
        occupancy=[len(np.unique(v)) for v in initial_trace.counts.T]
        first,best,best_analytical=None,None,None
        snapshots=[]
        examples=[]
        replay=None
        initial_metrics={}
        for step in range(9):
            votes=contributions(regular,ranked_x,True)
            ix,gains=_winner(scores[ranked],votes,labels)
            probe_votes=contributions(regular,probe_x,True)
            probe_gain,_=qualities(scores[probe],probe_votes,data.targets[probe])
            frame={"step":step,"comparison":gains.tolist(),"probe":probe_gain.tolist(),
                   "hashes":[_digest(m) for m in regular.program.modules],
                   "functional_distinct":len({v.tobytes() for v in votes.transpose(1,0,2)})}
            if step==0:
                initial_metrics=frame
            if ix is not None:
                selected=(step,regular.program.modules[ix],float(gains[ix]),ix)
                if first is None:
                    first=selected
                if best is None or selected[2]>best[2]:
                    best=selected
            if analytic:
                var=contributions(analytical,ranked_x,True)
                idx,alt=_winner(scores[ranked],var,labels)
                if idx is not None and (best_analytical is None or alt[idx]>best_analytical[2]):
                    best_analytical=(step,analytical.program.modules[idx],float(alt[idx]),idx)
                frame["analytical_comparison"]=alt.tolist()
            snapshots.append(frame)
            if step==8:
                continue
            rows=train[(8*trial+step)%len(train)]
            x=data.train[rows].astype(np.uint8)
            new=develop(regular,x,scores[rows],data.targets[rows],independent=True,objective="count")[0]
            if analytic:
                analytical=analytical_fit(analytical,x,scores[rows],data.targets[rows])
                fit = {}
                for name, model in (("ordinary", new), ("analytical", analytical)):
                    fit_votes = contributions(model, x, True)
                    fit_gains, _ = qualities(scores[rows], fit_votes, data.targets[rows])
                    fit[name] = summary(fit_gains)
                frame["post_update_fit"] = fit
            new_values=contributions(new,ranked_x,True)
            new_gains,_=qualities(scores[ranked],new_values,labels)
            doomed=np.flatnonzero((gains>0)&(new_gains<=0))
            frame["reversals"]=doomed.tolist()
            examples.append(rows)
            if replays and replay is None and trial<3:
                if len(doomed):
                    j=int(doomed[np.argmax(gains[doomed])])
                elif step==6:
                    j=int(np.argmax(gains-new_gains))
                else:
                    regular=new
                    continue
                before=bank(interface,(regular.program.modules[j],))
                after=bank(interface,(new.program.modules[j],))
                if before.program.modules!=after.program.modules:
                    replay={"step":step+1,"was_destroyed":bool(j in doomed),
                           "comparison_pre":float(gains[j]),"comparison_post":float(new_gains[j]),
                           "fit":decomposition(before,after,x,scores[rows],data.targets[rows]),
                           "external":decomposition(before,after,probe_x,scores[probe],data.targets[probe]),
                           "bounded":bounded(before,after,x,scores[rows],data.targets[rows],probe_x,scores[probe],
                                             data.targets[probe],np.random.default_rng(seed+trial))}
            regular=new
        row={"windows":snapshots,"initial_only":summary(np.asarray(initial_metrics["comparison"])),
             "initial_mixer_count_addresses":occupancy,"interference":replay}
        for key,selected in (("first",first),("window",best),("analytical",best_analytical)):
            if selected is None:
                row[key]=None
                continue
            step,module,rank_gain,j=selected
            model=replace(interface,modules=(module,))
            votes=cache_scores(model,data.train)
            full,sign=decide(scores,scores+votes,data.targets,"count")
            check,check_sign=decide(scores[probe],scores[probe]+votes[probe],data.targets[probe],"count")
            row[key]={"step":step,"index":j,"rank_gain":rank_gain,"full_gain":full,"full_sign":sign,
                      "probe_gain":check,"probe_sign":check_sign,"module":_rows((module,))[0],
                      "complexity":addition_cost(manager,module),"initial_mixer_addresses":occupancy[j],
                      "economy":movement(scores[probe],votes[probe],data.targets[probe]),
                      "mass":mass_sensitivity(scores[probe],votes[probe],data.targets[probe])}
        if first is not None:
            candidate=replace(interface,modules=(first[1],))
            correction=cache_scores(candidate,data.train)
            assessment=Assessment(0,set(map(int,ranked)))
            for step in range(1,9):
                ix=train[(8*trial+first[0]+step-1)%len(train)]
                gain=objective_gains(scores[ix],scores[ix]+correction[ix],data.targets[ix],"count")
                assessment.observe(0,ix,gain)
                if assessment.ready:
                    break
            row["ready"]={"published":assessment.ready,"wait":assessment.batches,"support":assessment.support,
                          "signed":assessment.signed,"squared":assessment.squared,"examples":assessment.examples,
                          "full_gain":row["first"]["full_gain"] if assessment.ready else None}
        final_votes=contributions(regular,ranked_x,True)
        gain,sign=qualities(scores[ranked],final_votes,labels)
        j=np.flatnonzero(sign>0)
        j=j[np.argsort(-gain[j],kind="stable")]
        costs = [addition_cost(manager, m) for m in regular.program.modules]
        probe_votes = contributions(regular, probe_x, True)
        probe_gain, _ = qualities(scores[probe], probe_votes, data.targets[probe])
        row["complexity_frontier"] = [
            {"cost": cost, "count": costs.count(cost),
             "maximum_comparison_gain": float(max(gain[i] for i, c in enumerate(costs) if c == cost)),
             "maximum_probe_gain": float(max(probe_gain[i] for i, c in enumerate(costs) if c == cost))}
            for cost in sorted(set(costs))
        ]
        row["overlap"]=[]
        for k in (2,4,8,16):
            if len(j)>=k:
                row["overlap"].append(overlap(scores[ranked],final_votes[:,j[:k]],labels))
        output["trials"].append(row)
    return output


def _remove(program,indices):
    indices=set(map(int,indices))
    return replace(program,modules=tuple(m for j,m in enumerate(program.modules) if j not in indices))


def nested_breadth(data, program, *, seed=120303):
    """Compare prefixes of the same independent module development stream."""
    scores = cache_scores(program, data.train)
    interface = replace(program, modules=())
    rank, probe = data.rotating[8], data.rotating[9]
    train = _fit_blocks(data, rank, probe, 101)
    ranked_x, probe_x = (data.train[ix].astype(np.uint8) for ix in (rank, probe))
    rng = np.random.default_rng(seed)
    trials = []
    for trial in range(6):
        draw = int(rng.integers(2**63))
        model = CompiledBank(initialize(784, 10, 64, draw))
        best = [*model.program.modules]
        best_votes = contributions(model, ranked_x, True)
        best_gain = np.zeros(len(best))
        best_steps = np.zeros(len(best), dtype=int)
        for step, fit in enumerate(train[8*trial:8*trial+8], 1):
            model = develop(model, data.train[fit].astype(np.uint8), scores[fit], data.targets[fit],
                            independent=True, objective="count")[0]
            votes = contributions(model, ranked_x, True)
            gains, _ = qualities(scores[rank], votes, data.targets[rank])
            tolerance = 32 * np.finfo(float).eps * (abs(gains) + abs(best_gain))
            better = gains > best_gain + tolerance
            for j in np.flatnonzero((abs(gains-best_gain) <= tolerance) & np.any(votes != best_votes, axis=(0, 2))):
                better[j] = decide(scores[rank]+best_votes[:, j], scores[rank]+votes[:, j],
                                   data.targets[rank], "count")[1] > 0
            for j in np.flatnonzero(better):
                best[j] = model.program.modules[j]
            best_gain[better] = gains[better]
            best_votes[:, better] = votes[:, better]
            best_steps[better] = step
        probe_votes = contributions(bank(interface, best), probe_x, True)
        probe_gains, _ = qualities(scores[probe], probe_votes, data.targets[probe])
        prefixes = []
        full_gains = {}
        for width in (4, 16, 64):
            index = _best(scores[rank], best_votes[:, :width], data.targets[rank], "count",
                          best_gain[:width], np.sign(best_gain[:width]).astype(np.int8))
            if index is not None and index not in full_gains:
                votes = cache_scores(replace(interface, modules=(best[index],)), data.train)
                full_gains[index] = decide(scores, scores+votes, data.targets, "count")[0]
            prefixes.append({"width": width, "index": index, "distinct": len({
                v.tobytes() for v in probe_votes[:, :width].transpose(1, 0, 2)}),
                "full_gain": full_gains.get(index)})
        trials.append({"draw": draw, "comparison": best_gain.tolist(), "independent": probe_gains.tolist(),
                       "best_steps": best_steps.tolist(), "prefixes": prefixes})
    return {"width": program.width, "rank_original_ids": data.original[rank].tolist(),
            "probe_original_ids": data.original[probe].tolist(), "trials": trials}


def deletion_assay(data,program,*,seed=120302):
    rank,probe=data.rotating[8],data.rotating[9]
    scores=cache_scores(program,data.train)
    parts=list(deletion_scores(program,data.train[rank].astype(np.uint8),scores[rank],data.targets[rank]))
    gain=np.concatenate([p[0] for p in parts])
    mass=np.concatenate([p[1] for p in parts])
    visited=np.concatenate([p[2] for p in parts])
    better=np.flatnonzero(gain>0)
    better=better[np.argsort(-gain[better],kind="stable")]
    chosen,fallback,joint,sign=recognize_deletion(scores[rank],data.targets[rank],better,[p[3] for p in parts])
    rng=np.random.default_rng(seed)

    def measure(ix):
        keep=replace(program,modules=tuple(program.modules[int(i)] for i in ix))
        delta=-cache_scores(keep,data.train)
        after=scores+delta
        if after.min()<0:
            raise AssertionError("deleted votes were not present")
        return {"modules":len(ix),"indices":list(map(int,ix)),
                "rank":movement(scores[rank],delta[rank],data.targets[rank]),
                "independent":movement(scores[probe],delta[probe],data.targets[probe]),
                "full":movement(scores,delta,data.targets),
                "compact_width":IncrementalConsolidator(_remove(program,ix),"count").width}

    sampled=[]
    for sign_name,subset in (("beneficial",better),("neutral",np.flatnonzero(gain==0)),
                             ("harmful",np.flatnonzero(gain<0))):
        explicit=np.unique(np.r_[subset[:3],rng.choice(subset,min(len(subset),6),replace=False)]) if len(subset) else []
        for i in explicit:
            sampled.append({"i":int(i),"rank_gain":float(gain[i]),"vote_mass":float(mass[i]),"class":sign_name,
                            "effect":measure((i,))})
    result={"width":program.width,"rank_gains":gain.tolist(),"rank_mass":mass.tolist(),
            "positive":int((gain>0).sum()),"neutral_loss":int((gain==0).sum()),
            "no_votes_on_rank":int((~visited).sum()),"harmful":int((gain<0).sum()),
            "singleton_verification":sampled,"joint_gain":joint,"joint_sign":sign}
    if chosen:
        evaluation=measure(chosen)
        result["rank_selected"]=evaluation
        result["top_singleton"]=measure(fallback)
        random=rng.choice(program.width,len(chosen),replace=False)
        result["count_random"]=measure(random)
        by_mass=np.argsort(mass,kind="stable")
        strata=np.array_split(by_mass,10)
        matched=[]
        for group in strata:
            target=int(np.isin(chosen,group).sum())
            matched.extend(rng.choice(group,target,replace=False).tolist())
        result["mass_stratified_random"]=measure(matched)
        pruned=_remove(program,chosen)
        result["matched_discovery_after_removal"]=frozen(data,pruned,trials=4,seed=seed,replays=False)
        result["matched_discovery_before_removal"]=frozen(data,program,trials=4,seed=seed,replays=False)
    return result


def actual_removal(data, scratch, name):
    """Reconstruct the first published removal and compare the same fresh candidate stream."""
    reference = _case_start(name)
    manager = IncrementalConsolidator(reference, "count")
    for path in sorted((scratch / name).glob("events-*.json.gz")):
        for row in read_gzip_report(path):
            change = row.get("transaction")
            if change is None:
                continue
            if change["kind"] == "add":
                manager.add(_decode(reference, change["modules"]).modules)
                continue
            before = manager.program()
            after = IncrementalConsolidator(_remove(before, change["removed"]), "count").program()
            if after.width != change["width_after"]:
                raise AssertionError("first deletion replay reached a different width")
            return {"update": row["update"], "removed": change["size"], "full_effect": change["full"],
                    "before": frozen(data, before, trials=6, seed=120305, replays=False),
                    "after": frozen(data, after, trials=6, seed=120305, replays=False)}
    raise ValueError(f"{name} had no accepted removal")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("early","late","deletion","analytical","actual-removal","breadth"),required=True)
    p.add_argument("--scratch",type=Path,default=Path("artifacts/step12c"))
    p.add_argument("--data-dir",type=Path,default=Path("data/mnist"))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    data=Data(args.data_dir)
    if args.panel == "actual-removal":
        results = {}
        for name in ("overgrown-delete", "overgrown-ready-delete16", "warm-ready-delete16"):
            results[name] = actual_removal(data, args.scratch, name)
            write_report(args.output, results)
            print("Completed actual-removal", name, flush=True)
        return
    if args.panel=="deletion":
        cases={"overgrown":_case_start("overgrown-ready16"),"archived-window":_read_case("count-rotating-window4"),
               "deteriorated-warm":_read_case("count-warm4"),"mature-reference":_case_start("warm-window16")}
    elif args.panel in ("analytical", "breadth"):
        cases={"intermediate":_width(read_gzip_report(args.scratch/"window16/epoch-015.json.gz")),
               "mature-reference":_case_start("warm-window16")}
        if args.panel == "breadth":
            cases = {"empty": ShallowProgram(784, 10), **cases,
                     "overgrown": _case_start("overgrown-ready16")}
    else:
        cases=anchors(args.scratch,args.panel)
    results={}
    for name,model in cases.items():
        if args.panel == "deletion":
            results[name] = deletion_assay(data, model)
        elif args.panel == "breadth":
            results[name] = nested_breadth(data, model)
        else:
            results[name] = frozen(data, model, analytic=args.panel=="analytical", replays=args.panel!="analytical")
        write_report(args.output,results)
        print("Completed",args.panel,name,model.width,flush=True)


if __name__=="__main__":
    main()
