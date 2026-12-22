"""Seeded request traces. Requested overlap is a content construction parameter;
actual token-prefix overlap is measured separately after model tokenization.
"""
import hashlib
import json
import random


def make_trace(count, seed=42, overlap=.5, length='medium', popularity='uniform', kind='plain', tenants=4,
               groups=None, shared_words=None, unique_words=None, tenant_mode='id'):
    """groups/shared_words/unique_words (routing plan, 2026-12-22): explicit group count and word
    counts (Case B: 24 groups, ~1,000-token prefix). tenant_mode 'group' gives each group its own
    tenant ('bench-g<group>'): the gateway's cache namespace is per tenant, so with 'id' a group's
    prefix is shared only by requests of the same tenant. Defaults reproduce earlier traces exactly."""
    if not 0<=overlap<=1 or count<1 or tenants<1 or tenant_mode not in ('id','group'):
        raise ValueError('invalid trace bounds')
    explicit=shared_words is not None
    if explicit and (unique_words is None or shared_words<1 or unique_words<1):
        raise ValueError('shared_words and unique_words go together')
    rng=random.Random(seed)
    sizes={'short':24,'medium':128,'long':640}
    rows=[]
    for i in range(count):
        n=sizes[rng.choice(list(sizes))] if kind=='mixed' else sizes[length]
        if explicit:n=shared_words+unique_words
        n_groups=groups or (8 if popularity=='zipf' else 4)
        group=rng.choices(range(n_groups),weights=[1/(j+1)**1.2 for j in range(n_groups)])[0] if popularity=='zipf' else i%n_groups
        if kind=='shift' and i>=count//2:group+=n_groups
        shared=shared_words if explicit else int(n*overlap)
        common=('Topic '+str(group)+': the observatory records wind and rainfall each evening. ').split()
        words=[common[j%len(common)] for j in range(shared)]
        # Unique text begins immediately when requested shared-content overlap is zero.
        unique=('Record '+str(i)+' '+str(rng.getrandbits(32))+' reports a clear sky over the valley. ').split()
        words += [unique[j%len(unique)] for j in range(n-shared)]
        text=' '.join(words)+' Summarize the observations.'
        messages=[dict(role='user',content=text)]
        if kind=='multi-turn':
            messages += [dict(role='assistant',content='The observations describe local weather conditions.'),
                         dict(role='user',content='Give a practical implication in two sentences.')]
        budget=rng.choice([16,32,64,128]) if kind=='mixed' else 32
        rows.append(dict(id=i,group=group,tenant='bench-g'+str(group) if tenant_mode=='group' else 'bench-'+str(i%tenants),messages=messages,max_tokens=budget,
                         requested_content_overlap=overlap,content_words=n,
                         prompt_sha256=hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()))
    return rows


def arrivals(count, rate, seed, kind='fixed'):
    if count<1 or rate<=0:raise ValueError('positive count/rate required')
    rng=random.Random(seed); due=0.; result=[]
    for i in range(count):
        result.append(due)
        factor=4 if kind=='bursty' and (i//16)%2==0 else .5 if kind=='bursty' else 1
        due += rng.expovariate(rate) if kind=='poisson' else 1/(rate*factor)
    return result


def prefix_overlap(tokens):
    """Max prior token-prefix match, not a promise that a worker caches it."""
    result=[]
    for i,t in enumerate(tokens):
        best=0
        for previous in tokens[:i]:
            n=0
            for a,b in zip(t,previous):
                if a!=b:break
                n+=1
            best=max(best,min(n,max(0,len(t)-1)))
        result.append(best/max(1,len(t)))
    return result


def plan(stage, repetitions=5, allow_fewer=False):
    # allow_fewer: 2026-12-21 user decision to cut the fixed-worker re-run to 3 repetitions (thermal throttling)
    if repetitions<5 and not allow_fewer:raise ValueError('primary comparisons require at least five repetitions')
    targets=['sequential','ours-one','upstream-one','upstream-three','round-robin','least-loaded','prefix-only','prefix-load']
    base=dict(concurrency=4,overlap=.5,length='medium',popularity='uniform',kind='plain',cache='warm',rate=0,arrival='fixed')
    cells=[]
    if stage in ('pilot','primary'):
        for target in targets:
            for cache in (['cold'] if stage=='pilot' else ['cold','warm']):
                cells.append(dict(base,target=target,cache=cache,concurrency=1 if target=='sequential' else 4))
    elif stage=='crossover':
        for target in targets[4:]:
            for overlap in (0,.25,.5,.75,.9):cells.append(dict(base,target=target,overlap=overlap,concurrency=8))
    elif stage=='load':
        for target in ('prefix-load','upstream-three'):
            for c in (1,4,8,16,32):cells.append(dict(base,target=target,concurrency=c))
            for rate in (1,4,8,16):cells.append(dict(base,target=target,concurrency=32,rate=rate,arrival='poisson'))
    elif stage=='workloads':
        variants=[dict(length='short'),dict(length='long'),dict(popularity='zipf'),dict(kind='multi-turn'),
                  dict(kind='mixed'),dict(kind='shift'),dict(rate=8,arrival='bursty')]
        for target in ('round-robin','prefix-load'):
            for variant in variants:cells.append(dict(base,**dict(variant,target=target)))
    else:raise ValueError('unknown stage')
    result=[]
    for repeat in range(1 if stage=='pilot' else repetitions):
        for index in (range(len(cells)) if repeat%2==0 else reversed(range(len(cells)))):
            result.append(dict(cells[index],repeat=repeat,cell=index,seed=42+repeat,stage=stage))
    return result


if __name__=='__main__':
    import argparse,pathlib
    p=argparse.ArgumentParser(description='write a seeded P1 trace as JSONL')
    p.add_argument('output');p.add_argument('--count',type=int,default=100);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--overlap',type=float,default=.5);p.add_argument('--length',choices=['short','medium','long'],default='medium')
    p.add_argument('--popularity',choices=['uniform','zipf'],default='uniform')
    p.add_argument('--kind',choices=['plain','multi-turn','mixed','shift'],default='plain')
    a=p.parse_args()
    rows=make_trace(a.count,a.seed,a.overlap,a.length,a.popularity,a.kind)
    path=pathlib.Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
