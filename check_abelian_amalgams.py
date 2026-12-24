"""Finite calculations for the abelian-extension criterion.

Python 3.11+, no dependencies. One unit is 12 ticks. No files are read.
The literal method multiplies in a wreath product, closes the price list
under conjugation, and computes distances. The compressed method works
with the hub and sums on the orbits of its growing subgroup.
"""
from collections import Counter, deque
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count, product

ONE = 12


def cyclic(n):
    return tuple(tuple((i+j) % n for j in range(n)) for i in range(n))


def dihedral(n):
    return tuple(tuple((i % n + (1 if i < n else -1)*(j % n)) % n
                       + n*((i//n) ^ (j//n)) for j in range(2*n))
                 for i in range(2*n))


def bit_graph(n, edges):
    def times(x, y):
        return x ^ y ^ sum((((x >> a) & (y >> b)) & 1) << (n+l)
                           for l,(a,b) in enumerate(edges))
    return tuple(tuple(times(x,y) for y in range(1 << (n+len(edges))))
                 for x in range(1 << (n+len(edges))))


def klein():
    return tuple(tuple(x ^ y for y in range(4)) for x in range(4))


def length_ok(m, length):
    assert min(length[1:]) > 0 and max(length) <= ONE and length[0] == 0
    for x, y in product(range(len(m)), repeat=2):
        assert length[m[x][y]] <= length[x]+length[y]
        assert length[m[x][y]] == length[m[y][x]]
        if not m[x][y]:
            assert length[x] == length[y]


def search(zero, edges, contradiction):
    heap, serial = [(0,0,zero)], count(1)
    dist = {zero: 0}
    while heap:
        cost, _, x = heappop(heap)
        if cost != dist[x]:
            continue
        if contradiction(x,cost):
            return False, len(dist)
        for y, fee in edges(x, ONE-cost):
            if cost+fee < dist.get(y,ONE):
                dist[y] = cost+fee
                heappush(heap,(cost+fee,next(serial),y))
    return True, len(dist)


class Hub:
    def __init__(self, m, lengths, subgroups):
        self.m, self.lengths = m, tuple(lengths)
        self.n = len(m)
        self.h = range(self.n)
        self.inv = tuple(m[x].index(0) for x in self.h)
        self.c = tuple(tuple(m[m[x][y]][self.inv[x]] for y in self.h) for x in self.h)
        self.sub = subgroups
        length_ok(m,lengths)
        assert all(m[x][0] == m[0][x] == x for x in self.h)
        assert all(m[m[x][y]][z] == m[x][m[y][z]] for x,y,z in product(self.h,repeat=3))
        for a in subgroups:
            assert 0 in a and len(set(a)) == len(a)
            assert all(m[x][y] == m[y][x] and m[x][y] in a for x,y in product(a,repeat=2))

    @lru_cache(None)
    def enlarge(self, J, x):
        if x in J:
            return J
        vertices, todo = set(J), list(J)
        while todo:
            y = todo.pop()
            for a in (*J,x):
                b = self.m[y][a]
                if b not in vertices:
                    vertices.add(b)
                    todo.append(b)
        return frozenset(vertices)

    @lru_cache(None)
    def orbits(self,J):
        return tuple(min(self.m[a][g] for a in J) for g in self.h)

    def compressed(self, limits):
        m, inv, lengths = self.m, self.inv, self.lengths
        # Each atomic vector contribution goes to a single orbit.
        atoms = [(h,None,lengths[h]) for h in self.h if h and lengths[h]<ONE]
        for i, ks in enumerate(self.sub):
            for k in ks:
                if not k:
                    continue
                fee = min(limits[i][k],limits[i][inv[k]])
                for g in self.h:
                    if lengths[k] < ONE:
                        atoms.append((0,(i,g,k),lengths[k]))
                    if fee < ONE:
                        atoms.append((self.c[g][k],(i,g,inv[k]),fee))
        atoms.sort(key=lambda t:t[2])
        def step(state,left):
            p,J,v = state
            for h,delta,cost in atoms:
                if cost >= left:
                    break
                J2 = self.enlarge(J,h)
                orbit = self.orbits(J2)
                totals = {}
                for a,g,k in v + ((delta,) if delta else ()):
                    label = (a,orbit[g])
                    totals[label] = m[totals.get(label,0)][k]
                z = tuple(sorted((a,g,k) for (a,g),k in totals.items() if k))
                yield (m[p][h],J2,z),cost

        def bad(state,cost):
            h,J,v = state
            if not v:
                return cost < lengths[h]
            return not h and len(v)==1 and v[0][1]==0 and cost < lengths[v[0][2]]
        return search((0,frozenset([0]),()),step,bad)

    def literal(self, limits, leaves=None):
        """Uncompressed semidirect product. A leaf is (table,length,embedding)."""
        n,m,inv = self.n,self.m,self.inv
        if leaves is None:
            leaves = []
            for a in self.sub:
                leaves.append((tuple(tuple(a.index(m[x][y]) for y in a) for x in a),
                               tuple(self.lengths[x] for x in a),{x:a.index(x) for x in a}))
        assert len(leaves)==len(self.sub)
        for a,(t,l,embed) in zip(self.sub,leaves):
            length_ok(t,l)
            assert set(embed)==set(a) and embed[0]==0
            assert all(t[x][y]==t[y][x] for x,y in product(range(len(t)),repeat=2))
            for k in a:
                assert l[embed[k]]==self.lengths[k]
                for h in a:
                    assert t[embed[k]][embed[h]]==embed[m[k][h]]
        size = n*len(leaves)
        origin = (0,)*size
        def coord(i,k):
            v=list(origin)
            v[n*i]=k
            return tuple(v)
        perm = tuple(tuple((j//n)*n + m[inv[h]][j%n] for j in range(size)) for h in self.h)
        tables = [leaves[j//n][0] for j in range(size)]
        neg = [tuple(row.index(0) for row in t) for t in tables]
        def times(a,b):
            h,v=a
            u,w=b
            perm_h=perm[h]
            return m[h][u],tuple(t[v[j]][w[perm_h[j]]] for j,t in enumerate(tables))
        def inverse(a):
            h,v=a
            return inv[h],tuple(neg[j][v[k]] for j,k in enumerate(perm[inv[h]]))
        required={(h,origin):self.lengths[h] for h in self.h}
        for i,(t,l,embed) in enumerate(leaves):
            required.update({(0,coord(i,x)):l[x] for x in range(len(t))})
        # The required subgroups generate the whole product. Take conjugacy
        # classes by a traversal using these generators and their inverses.
        generators=[(a,inverse(a)) for a in required if required[a]]
        prices=[(a,c) for a,c in required.items() if 0<c<ONE]
        for i,(_,_,embed) in enumerate(leaves):
            for k in self.sub[i]:
                if k and limits[i][k]<ONE:
                    diff=times(inverse((0,coord(i,embed[k]))),(k,origin))
                    prices.extend([(diff,limits[i][k]),(inverse(diff),limits[i][k])])
        best={}
        for start,price in sorted(prices,key=lambda pair:pair[1]):
            if start in best:
                continue
            best[start]=price
            todo=deque([start])
            while todo:
                x=todo.popleft()
                for g,gi in generators:
                    y=times(times(g,x),gi)
                    if y not in best:
                        best[y]=price
                        todo.append(y)
        priced=sorted(best.items(),key=lambda pair:pair[1])
        def step(x,left):
            for y,c in priced:
                if c>=left:
                    break
                yield times(x,y),c
        return search((0,origin),step,lambda x,amount:amount<required.get(x,0))


def limits(H, *fees):
    assert len(fees)==len(H.sub)
    return [{k:(v if k else 0) for k in a} for a,v in zip(H.sub,fees)]


def discrete(m):
    return (0,)+(ONE,)*(len(m)-1)

def run():
    checks=Counter()
    def check(H, fees, expected, family, direct=False, over=None):
        ok,states=H.compressed(fees)
        assert ok==expected,(family,fees,ok,expected)
        checks[family]+=1
        checks['compressed states']+=states
        if direct:
            literal,states=H.literal(fees)
            assert literal==ok,(family,fees,ok,literal)
            checks['literal comparisons']+=1
            checks['literal states']+=states
        if over is not None:
            assert ok
            passes,states=H.literal(fees,over)
            assert passes,(family,fees,over)
            checks['enlarged overgroup comparisons']+=1
            checks['enlarged states']+=states

    for n,threshold in [(3,6),(4,0),(5,6),(8,3)]:
        m=dihedral(n)
        H=Hub(m,discrete(m),[(0,n)])
        for a in range(13):
            long=None
            if n==3 and a in (threshold,8,11):
                long=[(cyclic(4),(0,6,12,6),{0:0,n:2})]
            check(H,limits(H,a),a>=threshold,'single reflection',n<=4,long)
    print('reflection test',dict(checks),flush=True)

    for w in range(1,13):
        H=Hub(dihedral(3),(0,w,w,12,12,12),[(0,3)])
        for a in range(8):
            check(H,limits(H,a),2*a>=w,'weighted S3',True)
    m=klein()
    H=Hub(m,(0,6,9,12),[(0,1,2,3)])
    for a,b,c in product([0,3,6,12],repeat=3):
        check(H,[{0:0,1:a,2:b,3:c}],True,'unequal budgets',a+b+c in (0,9,24,36))

    H=Hub(cyclic(3),(0,10,10),[(0,1,2)])
    for a,b in product([0,2,4,6,10,12],repeat=2):
        large=[(cyclic(6),(0,5,10,12,10,5),{0:0,1:2,2:4})] if a==b else None
        check(H,[{0:0,1:a,2:b}],True,'unequal inverse budgets',True,large)
    H=Hub(cyclic(2),(0,12),[(0,1),(0,1)])
    for a,b in product([0,3,6,12],repeat=2):
        long=[(cyclic(4),(0,6,12,6),{0:0,1:2}),(klein(),(0,12,7,7),{0:0,1:1})]
        check(H,limits(H,a,b),True,'repeated branches',True,long)
    print('direct products',dict(checks),flush=True)

    m=bit_graph(2,[(0,1)])
    for w in [1,4,6,9,12]:
        ll=tuple((ONE if x&3 else w if x else 0) for x in range(len(m)))
        H=Hub(m,ll,[(0,1),(0,2)])
        for a,b in product(range(7),repeat=2):
            check(H,limits(H,a,b),2*(a+b)>=w,'weighted edge')
    m=dihedral(4)
    H=Hub(m,discrete(m),[(0,2,4,6),(0,2,5,7)])
    for a,b in product([0,2,3,4,6,12],repeat=2):
        check(H,limits(H,a,b),a+b>=6,'overlapping Klein subgroups')
    print('simultaneous tests',dict(checks),flush=True)
    return checks


if __name__=='__main__':
    run()
