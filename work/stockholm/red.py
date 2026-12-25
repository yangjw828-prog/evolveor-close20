import json,collections,sys
def reduce(sets,verbose=True):
    """classic set-cover reductions; returns forced list and reduced list of sets (a relaxation-equivalent core)"""
    S=[frozenset(x) for x in sets]; forced=set(); 
    while True:
        S=sorted(set(S),key=len); keep=[]; occ=collections.defaultdict(list)
        for s in S:
            # subset check
            cand=set()
            dom=False
            for e in s:
                for i in occ[e]:
                    if keep[i]<=s: dom=True;break
                if dom:break
            if dom: continue
            for e in s: occ[e].append(len(keep))
            keep.append(s)
        S=keep; f={next(iter(s)) for s in S if len(s)==1}
        ch=False
        if f: forced|=f; S=[s for s in S if not s&f]; ch=True
        cols=collections.defaultdict(set)
        for i,s in enumerate(S):
            for e in s: cols[e].add(i)
        dead=set(); L=sorted(cols,key=lambda e:(len(cols[e]),e))
        for e in L:
            i0=next(iter(cols[e])); 
            for f2 in S[i0]:
                if f2!=e and f2 not in dead and cols[e]<=cols[f2] and (len(cols[e])<len(cols[f2]) or e>f2): dead.add(e);break
        if dead: S=[s-dead for s in S]; ch=True
        if not ch: break
    comp={}; 
    p={e:e for s in S for e in s}
    def f(a):
        while p[a]!=a: p[a]=p[p[a]];a=p[a]
        return a
    for s in S:
        s=list(s)
        for e in s[1:]: p[f(e)]=f(s[0])
    C=collections.Counter(f(e) for e in p)
    if verbose: print('forced',len(forced),'rows',len(S),'cols',len(p),'components',sorted(C.values(),reverse=True)[:20])
    return forced,S
if __name__=='__main__':
    pool=[x[0] for x in json.load(open(sys.argv[1]))]; r,S=reduce(pool)
