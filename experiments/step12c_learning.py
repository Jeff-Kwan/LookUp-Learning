"""Independent MNIST discovery, assessed publication and beneficial module removal."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import os
from pathlib import Path
from time import process_time

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.constructive import CompiledBank, ShallowProgram, initialize
from lcl.constructive_scale import contributions, decide, develop, metrics, objective_gains, packed_cache_scores
from lcl.constructive_transactions import Assessment, addition_cost, deletion_scores, recognize_deletion
from lcl.semantic_consolidation import IncrementalConsolidator

from .io import read_gzip_report, write_report
from .step12b_learning import BATCH, LANDMARKS, RESULTS, Case as PreviousCase, Data, _best, _decode, _digest, _rows
from .step12b_learning import _source as previous_source
from .step12b_learning import cache_scores
from .step12c_geometry import analytical_fit

ARCHIVE = RESULTS / "step12c"
WARM = "step124-checkpoints/epoch15/shallow512-42.npz"
OVERGROWN = "step12b/count-independent4-large/final.json.gz"
INTERMEDIATE = "step12c/window16/epoch-015.json.gz"


@dataclass(frozen=True)
class Case:
    name: str
    width: int = 16
    policy: str = "window"
    duration: int = 8
    seed: int = 42
    source: str | None = None
    deleting: bool = False
    cap: int = 4096


CASES = {c.name: c for c in (
    Case("window4", 4), Case("window16"), Case("window64", 64),
    Case("stream16", policy="stream"), Case("ready16", policy="ready"),
    Case("window16-long", duration=16),
    Case("window16-s43", seed=43), Case("window16-s44", seed=44),
    Case("ready16-s43", policy="ready", seed=43), Case("ready16-s44", policy="ready", seed=44),
    Case("warm-window16", source=WARM), Case("warm-ready16", policy="ready", source=WARM),
    Case("warm-ready-delete16", policy="ready", source=WARM, deleting=True),
    Case("warm-pooled16", policy="pooled", source=WARM),
    Case("overgrown-ready16", policy="ready", source=OVERGROWN, cap=16384),
    Case("overgrown-delete", policy="delete-only", source=OVERGROWN, deleting=True, cap=16384),
    Case("overgrown-ready-delete16", policy="ready", source=OVERGROWN, deleting=True, cap=16384),
    Case("intermediate-window16", source=INTERMEDIATE),
    Case("intermediate-analytical16", policy="analytical", source=INTERMEDIATE),
)}


def start(case, destination=None):
    if case.source is None:
        return ShallowProgram(784, 10), None
    path = RESULTS / case.source
    if case.source == INTERMEDIATE and destination is not None:
        path = destination / "window16/epoch-015.json.gz"
    if path.suffix == ".gz":
        return (ShallowProgram.from_payload(read_gzip_report(path)["active"]),
                hashlib.sha256(path.read_bytes()).hexdigest())
    program, source = previous_source(PreviousCase("warm", warm=case.source))
    return program, source["sha256"]


def bank(interface, modules):
    return CompiledBank(replace(interface, modules=tuple(modules)))


def qualities(scores, votes, labels):
    base = np.broadcast_to(scores[:, None], votes.shape)
    result = objective_gains(base, base+votes, labels, "count")
    means = result.mean(axis=0)
    absolute = abs(result).mean(axis=0)
    signs = np.sign(means).astype(np.int8)
    for j in np.flatnonzero((absolute > 0) & (abs(means) <= 32*np.finfo(float).eps*absolute)):
        means[j], signs[j] = decide(scores, scores + votes[:,j], labels, "count")
    return means, signs


def summary(values):
    return {"best": float(np.max(values)), "median": float(np.median(values)),
            "spread": float(np.max(values)-np.median(values)), "positive": int((values > 0).sum())}


def movement(scores, delta, labels):
    before = scores + 1
    total = before.sum(axis=1)
    added = delta.sum(axis=1)
    p = before / total[:, None]
    q = (before+delta)/(total+added)[:, None]
    gains = objective_gains(scores, scores+delta, labels, "count")
    good, bad = np.maximum(gains,0).sum(), np.maximum(-gains,0).sum()
    true = delta[np.arange(len(labels)),labels]
    result = {"n": float(total.mean()), "m": float(added.mean()), "true_votes": float(true.mean()),
              "rival_votes": float((added-true).mean()), "common_votes": float(delta.min(axis=1).mean()),
              "abstention": float((~delta.any(axis=1)).mean()), "tv": float(.5*abs(p-q).sum(axis=1).mean()),
              "gain": float(gains.mean()), "positive": float(good), "negative": float(bad),
              "retention": float((good-bad)/(good+bad)) if good+bad else None}
    if np.all(delta >= 0):
        lam = float((added/(total+added)).mean())
        result.update(mixture=lam, gain_per_vote=float(gains.mean()/added.mean()) if added.any() else None,
                      gain_per_mixture=float(gains.mean()/lam) if lam else None)
    return result


class Pool:
    """One aligned population. Rankings always belong to its frozen context."""

    def __init__(self, case, interface, saved=None):
        self.case, self.interface = case, interface
        self.rng = np.random.default_rng(case.seed)
        self.draws = 0
        self.reset()
        if saved:
            self.draws = saved["draws"]
            self.rng.bit_generator.state = saved["rng"]
            self.age = saved["age"]
            self.current = _decode(interface, saved["current"]).modules
            self.initial = _decode(interface, saved["initial"]).modules
            self.best = _decode(interface, saved["best"]).modules
            self.first = saved["first"]
            self.best_step = saved["best_step"]
            self.visits = [set(v) for v in saved["visits"]]

    def reset(self):
        self.age = 0
        self.current = self.initial = self.best = ()
        self.first = self.best_step = self.visits = []
        self.best_votes = self.best_gain = None

    def payload(self):
        return {"draws": self.draws, "rng": self.rng.bit_generator.state, "age": self.age,
                "current": _rows(self.current), "initial": _rows(self.initial), "best": _rows(self.best),
                "first": self.first, "best_step": self.best_step, "visits": [sorted(x) for x in self.visits]}

    def step(self, data, scores, fit, compare, *, publish):
        if not self.current:
            self.initial = initialize(self.interface.n_inputs,self.interface.classes,self.case.width,
                                      int(self.rng.integers(2**63))).modules
            self.current = self.best = self.initial
            self.first = [None]*self.case.width
            self.best_step = [0]*self.case.width
            self.visits = [{_digest(m)} for m in self.current]
            self.draws += self.case.width
        self.age += 1
        before = bank(self.interface,self.current)
        x = data.train[fit].astype(np.uint8)
        if self.case.policy == "analytical":
            t = process_time()
            changed = analytical_fit(before,x,scores[fit],data.targets[fit])
            time = {"conditional_update_cpu": process_time() - t}
            pre_fit = None
        else:
            changed, pre_fit, time = develop(before,x,scores[fit],data.targets[fit],independent=True,objective="count")
        post = changed.program.modules
        recurrences = 0
        for i,(a,b) in enumerate(zip(self.current,post,strict=True)):
            if a != b:
                digest = _digest(b)
                recurrences += int(digest in self.visits[i])
                self.visits[i].add(digest)
        self.current = post
        current_batch = self.case.policy in ("ready", "pooled", "stream")
        ix = fit if current_batch else compare
        base, labels = scores[ix], data.targets[ix]
        x_rank = x if current_batch else data.train[ix].astype(np.uint8)
        post_votes = contributions(changed,x_rank,True)
        gains, signs = qualities(base,post_votes,labels)
        visits = len(ix)*self.case.width
        if current_batch:
            pre_votes = pre_fit
            prior, prior_signs = qualities(base,pre_votes,labels)
            votes = pre_votes.copy()
            chosen = list(before.program.modules)
            steps = [self.age-1]*len(chosen)
            visits *= 2
        else:
            if self.best_votes is None:
                self.best_votes = contributions(bank(self.interface,self.best),x_rank,True)
                self.best_gain, _ = qualities(base,self.best_votes,labels)
                visits += len(ix)*self.case.width
            prior = self.best_gain.copy()
            prior_signs = np.sign(prior)
            votes = self.best_votes.copy()
            chosen = list(self.best)
            steps = self.best_step.copy()
        useful_now = (signs > 0) | (prior_signs > 0) if current_batch else signs > 0
        for j in np.flatnonzero(useful_now & np.equal(self.first, None)):
            self.first[j] = self.age
        change = gains-prior
        tolerance = 32*np.finfo(float).eps*(abs(gains)+abs(prior))
        improved = change > tolerance
        for j in np.flatnonzero((abs(change)<=tolerance) & np.any(votes!=post_votes,axis=(0,2))):
            improved[j] = decide(base+votes[:,j],base+post_votes[:,j],labels,"count")[1]>0
        for j in np.flatnonzero(improved):
            chosen[j],steps[j] = post[j],self.age
        votes[:,improved] = post_votes[:,improved]
        chosen_gain = np.where(improved,gains,prior)
        chosen_sign = np.where(improved,signs,prior_signs)
        self.best,self.best_step = tuple(chosen),steps
        if not current_batch:
            self.best_votes,self.best_gain = votes,chosen_gain
        close = self.age >= self.case.duration
        top = _best(base,votes,labels,"count",chosen_gain,chosen_sign) if publish and (current_batch or close) else None
        module = None if top is None else chosen[top]
        info = {"age":self.age,"recurrences":recurrences,"rank_visits":visits,
                "final":summary(gains),"best":summary(chosen_gain),"time":time,
                "doomed_pre":int(((prior_signs>0)&(signs<=0)).sum()) if current_batch else None}
        if close or top is not None:
            info.update(initial_gain=[0.]*self.case.width, best_gains=chosen_gain.tolist(),
                        last_gains=gains.tolist(), first_useful=self.first, best_steps=steps,
                        selected=top, selected_gain=None if top is None else float(chosen_gain[top]),
                        selected_hash=None if top is None else _digest(module))
        bundle = (self.initial,tuple(chosen),tuple(post),top) if close or top is not None else None
        if close or (top is not None and self.case.policy=="stream"):
            info["expired"] = self.case.width-int(top is not None)
            self.reset()
        return module,info,bundle


def _deletion(program, data, scores, indices):
    fit = data.train[indices].astype(np.uint8)
    parts = list(deletion_scores(program,fit,scores[indices],data.targets[indices]))
    gain = np.concatenate([p[0] for p in parts])
    candidates = np.flatnonzero(gain>0)
    candidates = candidates[np.argsort(-gain[candidates],kind="stable")]
    ix,fallback,amplified,sign = recognize_deletion(scores[indices],data.targets[indices],candidates,[p[3] for p in parts])
    return ix,fallback,{"positive":int(len(candidates)),"ranked":len(gain),"joint_gain":amplified,"joint_sign":sign,
                        "best":float(gain.max()),"median":float(np.median(gain)),"selected":len(ix)}


def _pending(modules, revision, ranked, *, removal=(), fallback=()):
    return {"modules":_rows(modules),"removal":list(removal),"fallback":list(fallback),
            "assessment":Assessment(revision,set(map(int,ranked))).payload()}


def _sample(data,scores,interface,bundle,fit,compare,probe,manager):
    initial,best,final,which = bundle
    result = {"cohorts":{}}
    for name,ix in (("fitting",fit),("comparison",compare),("independent",probe)):
        votes = contributions(bank(interface,best),data.train[ix].astype(np.uint8),True)
        end = contributions(bank(interface,final),data.train[ix].astype(np.uint8),True)
        means,_ = qualities(scores[ix],votes,data.targets[ix])
        ending,_ = qualities(scores[ix],end,data.targets[ix])
        result["cohorts"][name] = {"initial":[0.]*len(best),"best":means.tolist(),"final":ending.tolist()}
        if name=="independent":
            keys = votes.transpose(1,0,2).reshape(len(best),-1)
            norms = np.linalg.norm(keys,axis=1)
            kernel = keys.astype(float) @ keys.astype(float).T
            i,j = np.triu_indices(len(best),1)
            den = norms[i]*norms[j]
            similarity = kernel[i,j]/np.maximum(den,1)
            result.update(distinct=len({bytes(row) for row in keys}), cosine=float(similarity[den>0].mean()) if (den>0).any() else None)
            if which is not None:
                delta = votes[:,which]
                result["selected_effect"] = movement(scores[ix],delta,data.targets[ix])
                result["cost"] = addition_cost(manager,best[which])
                result["family_changes"] = [int((a^b).bit_count()) if k<2 else int(a!=b)
                                           for k,(a,b) in enumerate(zip(_rows((initial[which],))[0],_rows((best[which],))[0]))]
                trace = bank(interface,(best[which],)).trace(data.train[ix].astype(np.uint8),scores[ix])[0]
                result["hidden_change"] = float(trace.outputs[:,0].mean())
                result["output_change"] = float(delta.any(axis=1).mean())
    return result


def run(case,data,epochs,destination):
    root = destination / case.name
    save = root/"latest.json.gz"
    original, source_hash = start(case, destination)
    interface = replace(original,modules=())
    config = {"case":asdict(case),"dataset":data.metadata,"source_sha256":source_hash}
    clock, counts = Counter(),Counter()
    history, landmarks = [],{}
    pending = None
    manager = IncrementalConsolidator(original,"count")
    pool = Pool(case,interface)
    if save.exists():
        saved = read_gzip_report(save)
        if saved["configuration"]!=config:
            raise ValueError("checkpoint configuration changed")
        manager = IncrementalConsolidator(ShallowProgram.from_payload(saved["active"]),"count",layout=saved["layout"])
        pool = Pool(case,interface,saved["pool"])
        history,landmarks,pending = saved["history"],saved["landmarks"],saved["pending"]
        clock,counts = Counter(saved["clock"]),Counter(saved["counts"])
    t=process_time()
    scores = cache_scores(manager.program(),data.train)
    initial = saved["initial"] if history else {"width":manager.width,
        "training":metrics(scores,data.targets,"count"),
        "validation":metrics(cache_scores(manager.program(),data.validation),data.val_targets,"count")}
    clock["start_cpu"]+=process_time()-t
    if not history:
        landmarks.update({str(target): {"epoch": 0, "batch": 0, "width": manager.width}
                          for target in LANDMARKS if manager.width >= target})
    stop="epochs"
    pending_bank = None
    for epoch in range(len(history)+1,epochs+1):
        if manager.width>=case.cap:
            break
        records=[]
        deletion_due=case.deleting
        order=data.order(epoch)
        for batch,offset in enumerate(range(0,len(order),BATCH),1):
            t=process_time()
            fit=order[offset:offset+BATCH]
            update=counts["updates"]
            compare=data.rotating[(update//case.duration)%len(data.rotating)]
            row={"update":update+1,"batch":batch}
            sample = ((update//case.duration)%23==0 and (update%case.duration==case.duration-1))
            accepted=None
            if deletion_due and manager.width and pending is None:
                deletion_due=False
                chosen,fallback,info=_deletion(manager.program(),data,scores,compare)
                row["deletion_rank"]=info
                counts["deletion_rank_visits"]+=info["ranked"]*len(compare)
                if chosen:
                    active=manager.program()
                    pending=_pending([active.modules[i] for i in chosen],counts["revision"],np.r_[compare,fit],
                                     removal=chosen,fallback=fallback if chosen!=fallback else ())
                    pending_bank=None
                clock["deletion_ranking_cpu"]+=process_time()-t
                t=process_time()
            elif pending is not None:
                m=_decode(interface,pending["modules"])
                assess=Assessment.restore(pending["assessment"])
                if pending_bank is None:
                    pending_bank=CompiledBank(m)
                sign=-1 if pending["removal"] else 1
                delta=sign*packed_cache_scores(pending_bank,data.train[fit])
                gain=objective_gains(scores[fit],scores[fit]+delta,data.targets[fit],"count")
                visits=assess.observe(counts["revision"],fit,gain)
                counts["assessment_examples"]+=visits
                pending["assessment"]=assess.payload()
                row["assessment"]={"kind":"delete" if sign<0 else "add","m":assess.signed,"q":assess.squared,
                                   "support":assess.support,"batches":assess.batches,"new":visits}
                enough = assess.ready
                if case.policy == "pooled":
                    error = 32 * np.finfo(float).eps * (assess.squared * assess.examples) ** .5
                    enough = assess.examples > 0 and assess.signed > error
                if enough:
                    accepted=(m,pending["removal"],None)
                    pending,pending_bank=None,None
                elif assess.batches>=8:
                    counts["assessment_expired"]+=1
                    if pending["fallback"]:
                        i=pending["fallback"][0]
                        pending=_pending((manager.program().modules[i],),counts["revision"],
                                         assess.seen,removal=(i,))
                        counts["deletion_assessment_fallback"]+=1
                    else:
                        pending=None
                    pending_bank=None
                clock["assessment_cpu"]+=process_time()-t
                t=process_time()
            if case.policy!="delete-only":
                candidate,info,bundle=pool.step(data,scores,fit,compare,publish=pending is None and accepted is None)
                row["development"]=info
                counts["ranking_examples"]+=info["rank_visits"]
                counts["discovery_expired"]+=info.get("expired",0)
                counts["recurrences"]+=info["recurrences"]
                if sample and bundle:
                    stop_diag=process_time()
                    probe=data.probe[~np.isin(data.probe,np.r_[fit,compare])]
                    row["diagnostic"]=_sample(data,scores,interface,bundle,fit,compare,probe,manager)
                    clock["diagnostic_cpu"]+=process_time()-stop_diag
                    t+=process_time()-stop_diag
                if candidate is not None:
                    if case.policy in ("ready", "pooled"):
                        pending=_pending((candidate,),counts["revision"],fit)
                        pending_bank=None
                        counts["assessed_additions"]+=1
                        row["proposal_hash"]=_digest(candidate)
                    else:
                        accepted=(replace(interface,modules=(candidate,)),(),None)
                counts["development_examples"]+=len(fit)
            clock["development_and_ranking_cpu"]+=process_time()-t
            if accepted is not None:
                t=process_time()
                m, removal, vote_cache=accepted
                if vote_cache is None:
                    vote_cache=cache_scores(m,data.train)
                delta=-vote_cache if removal else vote_cache
                if (scores+delta<0).any():
                    raise AssertionError("withdrawal removed votes that did not exist")
                row["transaction"]={"kind":"delete" if removal else "add","size":m.width,
                    "width_before":manager.width,"modules":_rows(m.modules) if not removal else None,
                    "removed":removal,"fit":movement(scores[fit],delta[fit],data.targets[fit])}
                if removal or batch in (1,27,54,81,108) or sample:
                    row["transaction"]["full"]=movement(scores,delta,data.targets)
                scores+=delta
                if removal:
                    active=manager.program()
                    removed=set(removal)
                    manager=IncrementalConsolidator(replace(active,modules=tuple(
                        m for i,m in enumerate(active.modules) if i not in removed)),"count")
                    counts["removed"]+=len(removed)
                    counts["deletion_events"]+=1
                else:
                    manager.add(m.modules)
                    counts["added"]+=m.width
                    counts["addition_events"]+=1
                if pool.current:
                    counts["discovery_invalidated"]+=case.width
                    pool.reset()
                counts["revision"]+=1
                row["transaction"]["width_after"]=manager.width
                clock["transaction_cpu"]+=process_time()-t
            counts["updates"]+=1
            counts["exposure_examples"]+=len(fit)
            row["width"]=manager.width
            records.append(row)
            for target in LANDMARKS:
                if str(target) not in landmarks and manager.width>=target:
                    landmarks[str(target)]={"epoch":epoch,"batch":batch,"width":manager.width}
                    write_report(root/f"width-{target:04}.json.gz",{"active":manager.program().to_payload(),
                                 "landmark":landmarks[str(target)],"configuration":config,"pool":pool.payload(),
                                 "pending":pending,"layout":manager.layout(),"counts":dict(counts)})
            if manager.width>=case.cap:
                stop="width_cap"
                break
        t=process_time()
        active=manager.program()
        ix=data.probe
        if not np.array_equal(scores[ix],cache_scores(active,data.train[ix])):
            raise AssertionError("cached scores disagree with executable")
        if epoch in (1,5,15,30,60,100) or stop=="width_cap":
            if not np.array_equal(scores,cache_scores(active,data.train)):
                raise AssertionError("full score audit failed")
        train=metrics(scores,data.targets,"count")
        val=metrics(cache_scores(active,data.validation),data.val_targets,"count")
        clock["evaluation_cpu"]+=process_time()-t
        history.append({"epoch":epoch,"training":train,"validation":val,"width":active.width,
                        "distinct":manager.distinct(),"cpu":sum(clock.values()),"counts":dict(counts),
                        "instantiated":pool.draws})
        payload={"configuration":config,"initial":initial,"history":history,"counts":dict(counts),
                 "clock":dict(clock),"landmarks":landmarks,"pool":pool.payload(),"pending":pending,
                 "layout":manager.layout(),"active":active.to_payload(),"stop":stop}
        write_report(root/f"events-{epoch:03}.json.gz",records)
        if epoch in (1,5,15,30,60,100,epochs) or stop=="width_cap":
            write_report(root/f"epoch-{epoch:03}.json.gz",payload)
        write_report(save,payload)
        print(f"{case.name} e{epoch:03d} train {train['accuracy']:.4f}/{train['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} width {active.width} "
              f"add {counts['added']} del {counts['removed']} CPU {sum(clock.values()):.1f}s",flush=True)
        if stop=="width_cap":
            break


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",choices=CASES,required=True)
    parser.add_argument("--epochs",type=int,required=True)
    parser.add_argument("--destination",type=Path,default=Path("artifacts/step12c"))
    parser.add_argument("--data-dir",type=Path,default=Path("data/mnist"))
    args=parser.parse_args()
    if args.epochs<1:
        parser.error("choose a positive epoch budget")
    data=Data(args.data_dir)
    for name in args.case:
        run(CASES[name],data,args.epochs,args.destination)


if __name__=="__main__":
    main()
