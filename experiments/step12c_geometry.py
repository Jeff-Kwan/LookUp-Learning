"""Frozen same-edit interference, overlap certificates, and conditional fits."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from lcl.constructive import CompiledBank
from lcl.constructive_scale import (
    contributions, decide, develop, frozen_credit, grouped_evidence, objective_gains, probability,
)
from lcl.kernels import trace_bank


FAMILIES = ("mixer","receiving","head")


def _gain(scores, displacement, labels):
    after = scores + displacement
    if np.any(after < 0):
        raise ValueError("negative hypothetical count scores")
    return float(objective_gains(scores,after,labels,"count").mean())


def _isolated(old, trace, keys, family):
    """Every selected single edit as an exact example × edit × class delta."""
    width = old.program.classes
    h = trace.outputs[:,0]
    count = trace.counts[:,0]
    words = old.head_matrix[:,0]
    d = (words>>1).astype(np.int8)-(words&1).astype(np.int8)
    if family=="mixer":
        _,j,a = keys.T
        changes = (trace.inputs[:,j]==a)*(1-2*old.mixer[0,j,a].astype(np.int8))
        hidden = old.receiving[0,count[:,None]+changes].astype(np.int8)-h[:,None]
        return hidden[:,:,None]*d
    if family=="receiving":
        _,k=keys.T
        hidden=(count[:,None]==k)*(1-2*old.receiving[0,k].astype(np.int8))
        return hidden[:,:,None]*d
    c,a=keys.T
    out=np.zeros((len(h),len(keys),width),dtype=np.int8)
    out[:,np.arange(len(c)),c]=(h[:,None]==a)*(1-2*old.head[c,a].astype(np.int8))
    return out


def _edits(old,new):
    return {k:np.argwhere(getattr(old,k)!=getattr(new,k)) for k in FAMILIES}


def decomposition(old,new,x,active,labels):
    """Replay each family set exactly, measuring its validity and loss terms."""
    prior = old.scores(x)
    base = active+prior
    trace = trace_bank(x,old.mixer,old.receiving)
    keys=_edits(old,new)
    per={}
    for family in FAMILIES:
        change = _isolated(old,trace,keys[family],family)
        if change.shape[1]:
            expanded=np.broadcast_to(base[:,None],change.shape)
            rows=objective_gains(expanded,expanded+change,labels,"count")
            per[family]=(change.sum(axis=1,dtype=np.int32),float(rows.mean(axis=0).sum()))
        else:
            per[family]=(np.zeros_like(base),0.)
    replay = {}
    for k in range(1,4):
        for subset in combinations(FAMILIES,k):
            delta_hat=sum(per[name][0] for name in subset)
            p=sum(per[name][1] for name in subset)
            model=old.revised(**{name:getattr(new if name in subset else old,name) for name in FAMILIES})
            revised=CompiledBank(model)
            actual=revised.scores(x)-prior
            effect=_gain(base,actual,labels)
            p0=probability(base,"count")
            p1=probability(base+actual,"count")
            valid=np.all(base+delta_hat>=0)
            approx=_gain(base,delta_hat,labels) if valid else None
            replay["+".join(subset)]={
                "entries":sum(len(keys[name]) for name in subset),"p":p,"actual_gain":effect,
                "additive_gain":approx,"invalid_rows":int((base+delta_hat<0).any(axis=1).sum()),
                "objective_interference":None if approx is None else p-approx,
                "computational_interference":None if approx is None else approx-effect,
                "gain_retention":effect/p if p>1e-15 else None,
                "nonadditive_fraction":float((delta_hat!=actual).any(axis=1).mean()),
                "score_nonadditivity_l1":float(abs(delta_hat-actual).sum(axis=1).mean()),
                "tv":float(.5*abs(p1-p0).sum(axis=1).mean()),
            }
    observed=trace.outputs[:,0].astype(int)
    h1=trace_bank(x,new.mixer,new.receiving).outputs[:,0].astype(int)
    b0,b1=old.head[:,0].astype(int),new.head[:,0].astype(int)
    d0,d1=old.head[:,1].astype(int)-b0,new.head[:,1].astype(int)-b1
    dh,dd=h1-observed,d1-d0
    interaction=dh[:,None]*dd
    expected=(b1-b0)+dh[:,None]*d0+observed[:,None]*dd+interaction
    np.testing.assert_array_equal(new.scores(x)-prior,expected)
    rank=int(np.linalg.matrix_rank(observed[:,None]*d0))
    if rank>1:
        raise AssertionError("single nonconstant module exceeded rank one")
    return {"subsets":replay,"rank":rank,"changed_hidden_fraction":float((dh!=0).mean()),
            "hidden_readout_interaction_l1":float(abs(interaction).sum(axis=1).mean()),
            "changed_output_fraction":float((expected!=0).any(axis=1).mean())}


def bounded(old,new,x,active,labels,check_x,check_active,check_labels,rng):
    """Matched half-proposal controls evaluated on identical fitting and independent rows."""
    keys=_edits(old,new)
    all_locations=[(kind,tuple(i)) for kind in FAMILIES for i in keys[kind]]
    trace,_,q,plus,minus=frozen_credit(old,x,active,labels,True,"count")
    evidence=grouped_evidence(old,trace,q,plus,minus)
    ranked=sorted(range(len(all_locations)),key=lambda i:
                  -evidence[all_locations[i][0]][0][all_locations[i][1]])
    count=len(ranked)//2
    if not count:
        return None

    def replay(indices):
        arrays={name:getattr(old,name).copy() for name in FAMILIES}
        for loc in indices:
            f,p=all_locations[loc]
            arrays[f][p]^=1
        candidate=CompiledBank(old.revised(**arrays))
        return {"fit":_gain(active+old.scores(x),candidate.scores(x)-old.scores(x),labels),
                "transfer":_gain(check_active+old.scores(check_x),
                                 candidate.scores(check_x)-old.scores(check_x),check_labels)}
    return {"edits":len(ranked),"reduced_edits":count,"full":replay(ranked),
            "ranked_half":replay(ranked[:count]),
            "random_half":[replay(rng.choice(len(ranked),count,replace=False)) for _ in range(4)]}


def _amplified(scores,votes,labels,objective,multiplier,included):
    base=np.broadcast_to(scores[:,None],votes.shape)
    gains=objective_gains(base,base+multiplier[:,None,None]*votes,labels,objective)
    if objective=="raw":
        weights=included/np.maximum(multiplier,1)[:,None]
    else:
        n=scores.sum(axis=1)+scores.shape[1]
        m=votes.sum(axis=2)
        weights=(n[:,None]+multiplier[:,None]*m)*included
        weights=weights/(np.maximum(multiplier,1)*(n+m.sum(axis=1)))[:,None]
    return np.sum(weights*gains,axis=1)


def overlap(scores,votes,labels):
    """Exact joint outcomes and uniform and row-overlap-dependent Jensen bounds."""
    combined=votes.sum(axis=1,dtype=np.int32)
    n,k,c = votes.shape
    flat=votes.transpose(1,0,2).reshape(k,-1).astype(float)
    lengths=np.linalg.norm(flat,axis=1)
    cosine=(flat@flat.T)/np.maximum(lengths[:,None]*lengths,1)
    occur=votes.any(axis=2)
    multiplicity=occur.sum(axis=1)
    affine=votes.astype(float)-votes.mean(axis=0,keepdims=True)
    spectrum=np.linalg.svd(affine.reshape(n,-1),compute_uv=False)
    tol=max(affine.shape)*np.finfo(float).eps*spectrum.max(initial=0)
    s=spectrum[spectrum>tol]
    weight=s/s.sum() if len(s) else s
    ii,jj=np.triu_indices(k,1)
    effects={"size":k,"mean_overlap":float(multiplicity.mean()),"max_overlap":int(multiplicity.max()),
             "mean_cosine":float(cosine[ii,jj].mean()) if len(ii) else None,
             "nonconstant_rank":int(len(s)),"effective_rank":float(np.exp(-np.sum(weight*np.log(weight)))) if len(s) else 0.}
    for objective in ("count","raw"):
        active=votes if objective=="count" else votes-votes[:,:,:1]
        local=active.any(axis=2)
        joint=objective_gains(scores,scores+combined,labels,objective)
        plain=_amplified(scores,active,labels,objective,np.full(n,k),np.ones((n,k),dtype=bool))
        refined=_amplified(scores,active,labels,objective,local.sum(axis=1),local)
        if np.any(joint+3e-11<plain) or np.any(joint+3e-11<refined):
            raise AssertionError("convexity certificate failed on a row")
        single=objective_gains(np.broadcast_to(scores[:,None],votes.shape),scores[:,None]+votes,labels,objective)
        p=single.mean(axis=0).sum()
        pair=[]
        for i,j in zip(ii,jj,strict=True):
            move=objective_gains(scores,scores+votes[:,i]+votes[:,j],labels,objective)
            pair.append(float((single[:,i]+single[:,j]-move).mean()))
        effects[objective]={"single_sum":float(p),"joint":float(joint.mean()),"bound":float(plain.mean()),
            "overlap_bound":float(refined.mean()),"retention":float(joint.mean()/p) if p>1e-15 else None,
            "pair_interactions":pair,
            "shared_benefit":float(np.mean((single[:,ii]>0)&(single[:,jj]>0))) if len(ii) else None,
            "shared_harm":float(np.mean((single[:,ii]<0)&(single[:,jj]<0))) if len(ii) else None}
    return effects


def mass_sensitivity(scores,votes,labels):
    """Keep predictive probabilities fixed while mathematically varying mass."""
    a=scores+1
    n=a.sum(axis=1)
    m=votes.sum(axis=1)
    a_y=a[np.arange(len(labels)),labels]
    v_y=votes[np.arange(len(labels)),labels]
    direction=np.divide(v_y*n,a_y*m,where=m>0,out=np.ones(len(m)))-1
    p=a/n[:,None]
    results=[]
    for scale in (.25,.5,1.,2.,4.):
        lam=m/(scale*n+m)
        q=(scale*a+votes)/(scale*n+m)[:,None]
        results.append({"scale":scale,"gain":float(np.log1p(lam*direction).mean()),
                        "tv":float(.5*abs(q-p).sum(axis=1).mean()),"lambda":float(lam.mean())})
    return {"direction_on_voted_rows":float(direction[m>0].mean()) if (m>0).any() else None,
            "positive_direction_fraction":float((direction[m>0]>0).mean()) if (m>0).any() else None,
            "scales":results}


def optimum_output(active,labels,previous):
    """Optimize one addressed Boolean vote vector by enumerating its C+1 masses."""
    if not len(active):
        return previous.copy()
    c=active.shape[1]
    a=active+1
    n=a.sum(axis=1)
    wants=np.bincount(labels,weights=np.log1p(1/a[np.arange(len(labels)),labels]),minlength=c)
    order=np.argsort(-wants,kind="stable")
    masses=np.arange(c+1)
    gain=np.r_[0.,wants[order].cumsum()]-np.log1p(masses[:,None]/n).sum(axis=1)
    proposal=np.zeros(c,dtype=np.uint8)
    proposal[order[:int(gain.argmax())]]=1
    if decide(active + previous, active + proposal, labels, "count")[1] > 0:
        return proposal
    return previous.copy()


def analytical_fit(old,x,active,labels):
    """One unified mixer proposal followed by two frozen conditional optimizations."""
    fresh=develop(old,x,active,labels,independent=True,objective="count")[0]
    activation=old.receiving.copy()
    head=old.head.copy()
    traces=trace_bank(x,fresh.mixer,activation)
    zero,one=(old.head_matrix.T & 1),(old.head_matrix.T >> 1)
    base=active[:,None]+zero
    q=objective_gains(base,active[:,None]+one,labels,"count")
    for i in range(old.program.width):
        sums=np.bincount(traces.counts[:,i],weights=q[:,i],minlength=activation.shape[1])
        forced=activation[i].copy()
        # Recheck cancellation at a receiving address from the complete two logits.
        absolute=np.bincount(traces.counts[:,i],weights=abs(q[:,i]),minlength=activation.shape[1])
        close=(absolute>0)&(abs(sums)<=32*np.finfo(float).eps*absolute)
        for k in np.flatnonzero(close):
            ix=traces.counts[:,i]==k
            sums[k],_=decide(
                base[ix,i],(active[:,None]+one)[ix,i],labels[ix],"count")
        forced[sums>0]=1
        forced[sums<0]=0
        activation[i]=forced
        h=forced[traces.counts[:,i]]
        for a in (0,1):
            ix=h==a
            head[i::old.program.width,a]=optimum_output(active[ix],labels[ix],head[i::old.program.width,a])
    return CompiledBank(old.revised(fresh.mixer,activation,head))
