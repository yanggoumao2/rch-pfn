# Rough slot simulation (estimate only). t=0 is 12-14 01:00.
import heapq, itertools, random
def sim(policy, c_hours, dur_scale=1.0, loops=True, seed=0):
    rnd = random.Random(seed)
    D = lambda h: h*dur_scale
    # running jobs: (end_time, gpu, kind, owner)
    running = [(1-0, 1,'O1','v5'), (5.4/15*12,1,'O2','v5'), (9.8/15*12,1,'O2','v5'),
               (12.5/15*12,0,'O2','v5'), (6.2/15*9,0,'O1','v5'), (14.4/15*18,0,'O3','v5'), (14.2/15*14,0,'Bonly','v5')]
    running = [(D(e),g,k,o) for e,g,k,o in running]
    v5q = ['O3']*4 + ['Bonly']*4 + ['O5']*3
    v5dur = {'O3':18,'Bonly':14,'O5':12}
    sq = ['twopass-n6-s0'] + ['n12']*6 + (['loop']*6 if loops else []) + ['n6-s34']*4 + (['loop']*5 if loops else [])
    t = 0.0; v5_end = None; s_end = None; c_end = c_hours
    def can(g, owner, kind):
        if sum(1 for r in running) >= 7: return False
        if g == 0 and t < c_end: return False
        if g == 0 and owner == 's' and policy == 'hold': return False
        cap = 4 if g == 0 else 3
        if sum(1 for r in running if r[1]==g) >= cap: return False
        if kind == 'O3' and sum(1 for r in running if r[1]==g and r[2]=='O3') >= 1: return False
        return True
    while True:
        # dispatch: each free opportunity, decide who gets it
        changed = True
        while changed:
            changed = False
            for g in (1, 0):
                cands = []
                if v5q:
                    k = next((k for k in v5q if can(g,'v5',k)), None)
                    if k: cands.append(('v5',k))
                if sq and can(g,'s','x'): cands.append(('s',sq[0]))
                if not cands: continue
                own,k = cands[0] if len(cands)==1 else rnd.choice(cands)
                if own=='v5': v5q.remove(k); running.append((t+D(v5dur[k]),g,k,'v5'))
                else: sq.pop(0); running.append((t+D(9),g,'s','s'))
                changed = True
        if not running: break
        running.sort(); e,g,k,o = running.pop(0); t = e
        if o=='v5' and not v5q and not any(r[3]=='v5' for r in running): v5_end = t
        if o=='s' and not sq and not any(r[3]=='s' for r in running): s_end = t
        if t < c_end and not running: t = c_end
    return v5_end, s_end
import statistics as st
for loops in (True, False):
    for pol in ('hold','free'):
        for c in (8, 14):
            for ds in (0.85, 1.0, 1.2):
                r = [sim(pol,c,ds,loops,s) for s in range(40)]
                print(f"loops={loops!s:5} {pol:4} C={c:2}h dur×{ds}: V5 done {st.median(x[0] for x in r):5.1f}h  scale done {st.median(x[1] for x in r):5.1f}h")
