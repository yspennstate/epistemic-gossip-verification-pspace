#!/usr/bin/env python3
"""Exact regular-language semantics, plus independent finite-state checks.

No bounded-history model is used to interpret K.  The saturation DFA below
matches an entire local observation word against arbitrarily long histories.
Run: python3 explore.py --output checks.json
"""
from __future__ import annotations
import argparse
from collections import deque
from functools import lru_cache
from itertools import product
import json
import random


class DFA:
    def __init__(self, alphabet, trans, final, start=0):
        self.alphabet = tuple(alphabet)
        self.trans = tuple(tuple(row) for row in trans)
        self.final = frozenset(final)
        self.start = start

    def accepts(self, word):
        q = self.start
        for c in word:
            q = self.trans[q][self.alphabet.index(c)]
        return q in self.final

    def complement(self):
        return DFA(self.alphabet, self.trans,
                   set(range(len(self.trans))) - self.final, self.start)

    def minimize(self):
        # Independent partition refinement; all constructors produce reachable DFAs.
        block = [int(q in self.final) for q in range(len(self.trans))]
        while True:
            ids = {}
            new = []
            for q, row in enumerate(self.trans):
                key = (q in self.final, tuple(block[t] for t in row))
                new.append(ids.setdefault(key, len(ids)))
            if new == block:
                break
            block = new
        reps = {}
        for q, b in enumerate(block):
            reps.setdefault(b, q)
        return DFA(self.alphabet,
                   [[block[t] for t in self.trans[reps[b]]] for b in range(len(reps))],
                   {block[q] for q in self.final}, block[self.start])


def reachable_dfa(alphabet, start, step, accepting):
    states, ids, rows, final = [start], {start: 0}, [], set()
    for q in states:
        if accepting(q):
            final.add(ids[q])
        row = []
        for c in alphabet:
            t = step(q, c)
            if t not in ids:
                ids[t] = len(states)
                states.append(t)
            row.append(ids[t])
        rows.append(row)
    return DFA(alphabet, rows, final).minimize()


class Gossip:
    def __init__(self, n, directed=True):
        self.n = n
        self.calls = tuple((a, b) for a in range(n) for b in range(n)
                           if a != b and (directed or a < b))
        self.root = tuple(1 << a for a in range(n))
        self.states, self.state_id = [self.root], {self.root: 0}
        for s in self.states:
            for c in self.calls:
                t = self.step(s, c)
                if t not in self.state_id:
                    self.state_id[t] = len(self.states)
                    self.states.append(t)
        self.next = [[self.state_id[self.step(s, c)] for c in self.calls]
                     for s in self.states]
        self.compiled = {}

    @staticmethod
    def step(s, c):
        a, b = c
        t = list(s)
        t[a] = t[b] = s[a] | s[b]
        return tuple(t)

    def run(self, word):
        s = self.root
        for c in word:
            s = self.step(s, c)
        return s

    def view(self, a, word):
        s, v = self.root, []
        for c in word:
            s = self.step(s, c)
            if a in c:
                v.append((c, s[a]))
        return tuple(v)

    def compile(self, f):
        if f in self.compiled:
            return self.compiled[f]
        op = f[0]
        if op == 'F':
            _, a, b = f
            d = DFA(self.calls, self.next,
                    {i for i, s in enumerate(self.states) if s[a] & (1 << b)}).minimize()
        elif op == 'not':
            d = self.compile(f[1]).complement()
        elif op == 'and':
            left, right = self.compile(f[1]), self.compile(f[2])
            d = reachable_dfa(self.calls, (left.start, right.start),
                lambda q, c: (left.trans[q[0]][self.calls.index(c)],
                              right.trans[q[1]][self.calls.index(c)]),
                lambda q: q[0] in left.final and q[1] in right.final)
        elif op == 'K':
            _, a, child = f
            d = self.saturate(a, self.compile(child).complement()).complement().minimize()
        else:
            raise ValueError(f)
        self.compiled[f] = d
        return d

    def saturate(self, a, language):
        """DFA for {w: some v in language has view_a(v)=view_a(w)}."""
        hidden = [i for i, c in enumerate(self.calls) if a not in c]
        visible = [i for i, c in enumerate(self.calls) if a in c]

        @lru_cache(None)
        def closure(subset):
            todo = list(subset)
            seen = set(subset)
            for s, q in todo:
                for i in hidden:
                    t = (self.next[s][i], language.trans[q][i])
                    if t not in seen:
                        seen.add(t)
                        todo.append(t)
            return frozenset(seen)

        start_set = closure(frozenset({(0, language.start)}))

        def advance(state, c):
            s, subset = state
            i = self.calls.index(c)
            t = self.next[s][i]
            if a not in c:
                return (t, subset)
            observed = self.states[t][a]
            out = set()
            for r, q in subset:
                u = self.next[r][i]
                if self.states[u][a] == observed:
                    out.add((u, language.trans[q][i]))
            return (t, closure(frozenset(out)))

        return reachable_dfa(self.calls, (0, start_set), advance,
                             lambda z: any(q in language.final for _, q in z[1]))

    def possible_states_independent(self, a, observation):
        """Exact depth-one oracle: BFS on (secret situation, observation index).

        Uses sets of secret names, independently of the bitmask transition table.
        Hidden cycles are exhausted, so the histories are unbounded.
        """
        root = tuple(frozenset({i}) for i in range(self.n))
        todo, seen, answer = deque([(root, 0)]), {(root, 0)}, set()
        while todo:
            s, j = todo.popleft()
            if j == len(observation):
                answer.add(tuple(sum(1 << b for b in x) for x in s))
            for c in self.calls:
                x, y = c
                t = list(s)
                t[x] = t[y] = s[x] | s[y]
                t = tuple(t)
                k = j
                if a in c:
                    label = (c, sum(1 << b for b in t[a]))
                    if j == len(observation) or observation[j] != label:
                        continue
                    k += 1
                if (t, k) not in seen:
                    seen.add((t, k))
                    todo.append((t, k))
        return answer

    def deletion(self, word, protected=None):
        """First middle-of-three deletion with identical post-call union."""
        s, occurrences = self.root, {}
        for j, c in enumerate(word):
            s = self.step(s, c)
            if protected is not None and protected in c:
                continue
            key = (c, s[c[0]])
            positions = occurrences.setdefault(key, [])
            positions.append(j)
            if len(positions) == 3:
                k = positions[1]
                return word[:k] + word[k+1:]
        return None

    def normalize(self, word, protected=None):
        while True:
            new = self.deletion(word, protected)
            if new is None:
                return word
            word = new


def F(a, b): return ('F', a, b)
def K(a, f): return ('K', a, f)
def Not(f): return ('not', f)
def And(f, g): return ('and', f, g)
def Or(f, g): return Not(And(Not(f), Not(g)))
def Implies(f, g): return Or(Not(f), g)
def Iff(f, g): return And(Implies(f, g), Implies(g, f))


def All(fs):
    fs = list(fs)
    if not fs:
        return F(0, 0)
    out = fs[0]
    for f in fs[1:]:
        out = And(out, f)
    return out


def size(f):
    if f[0] == 'F': return 1
    if f[0] == 'not': return 1 + size(f[1])
    if f[0] == 'K': return 1 + size(f[2])
    return 1 + size(f[1]) + size(f[2])


def token(j):
    return j+2


def pattern(m, hub, prefix):
    return All([F(0,0)]+[Not(F(hub,token(j))) for j in range(prefix,m)])


def domain(m, i):
    a,b=i%2,1-i%2
    return All([F(0,0)]+[Iff(F(a,token(j)),F(b,token(j))) for j in range(i)]
               +[Not(F(b,token(j))) for j in range(i+1,m)])


def translate_qbf(m, quantifiers, matrix):
    """matrix is already translated to atoms of the last observer m%2."""
    out = matrix
    for i in reversed(range(m)):
        d = domain(m,i)
        out = Not(K(i%2,Not(And(d,out)))) if quantifiers[i]=='E' else K(i%2,Implies(d,out))
    return out


def set_transcript(n, word):
    """Independent set-valued simulator for the pruning audit."""
    s = [set([i]) for i in range(n)]
    transcript = []
    for a,b in word:
        union = s[a] | s[b]
        s[a],s[b] = set(union),set(union)
        transcript.append(frozenset(union))
    return tuple(frozenset(x) for x in s), transcript


def prune_independent(n, word, a):
    final, transcript = set_transcript(n,word)
    allowed = final[a]
    result = tuple(c for c,u in zip(word,transcript) if u <= allowed)
    final2, transcript2 = set_transcript(n,result)
    assert [u for u in transcript if u <= allowed] == transcript2
    view1 = [(c,u) for c,u in zip(word,transcript) if a in c]
    view2 = [(c,u) for c,u in zip(result,transcript2) if a in c]
    assert view1 == view2
    for j in range(n):
        if j not in allowed:
            assert final2[j] == frozenset({j})
        else:
            assert final2[j] <= allowed
    return result


def extend_assignment(m, i, word, value):
    n=m+2
    a,b=i%2,1-i%2
    original,_=set_transcript(n,word)
    prefix=[token(j) in original[a] for j in range(i)]
    masks=tuple(sum(1<<j for j in s) for s in original)
    assert eval_prop(pattern(m,a,i),masks)
    out=prune_independent(n,word,a)
    for j,bit in enumerate(prefix+[value]):
        if bit:
            out += ((b,token(j)),)
    result,_=set_transcript(n,out)
    result_masks=tuple(sum(1<<j for j in s) for s in result)
    assert eval_prop(domain(m,i),result_masks)
    assert eval_prop(pattern(m,b,i+1),result_masks)
    def view(w):
        _,tr=set_transcript(n,w)
        return [(c,u) for c,u in zip(w,tr) if a in c]
    assert view(word)==view(out)
    assert [token(j) in result[b] for j in range(i+1)] == prefix+[value]
    return out


def words(alphabet, length):
    for k in range(length + 1):
        yield from product(alphabet, repeat=k)


def eval_prop(f, s):
    if f[0] == 'F': return bool(s[f[1]] & (1 << f[2]))
    if f[0] == 'not': return not eval_prop(f[1], s)
    if f[0] == 'and': return eval_prop(f[1], s) and eval_prop(f[2], s)
    raise ValueError(f)


def terminal_language(g, rules, goal):
    # A second use of exact regular semantics: execute all guards in product.
    ds = [g.compile(f) for f, c in rules] + [g.compile(goal)]
    start = tuple(d.start for d in ds)
    queue, seen, terminals, bad = deque([start]), {start}, 0, 0
    while queue:
        q = queue.popleft()
        enabled = {c for i, (f, c) in enumerate(rules) if q[i] in ds[i].final}
        if not enabled:
            terminals += 1
            bad += q[-1] not in ds[-1].final
        for c in enabled:
            j = g.calls.index(c)
            t = tuple(d.trans[z][j] for d, z in zip(ds, q))
            if t not in seen:
                seen.add(t)
                queue.append(t)
    return {'product_states': len(seen), 'terminal_product_states': terminals,
            'bad_terminal_product_states': bad, 'correct': bad == 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='checks.json')
    args = parser.parse_args()
    rng = random.Random(596)
    report = {'semantics': 'directed calls, private, post-merge observations; unrestricted histories',
              'seed': 596}
    models = {n: Gossip(n) for n in range(1, 5)}
    report['reachable_secret_states'] = {str(n): len(g.states) for n, g in models.items()}
    # Quantitative counting and rank arguments, independently exhausted for n<=4.
    bounds = []
    for n, g in models.items():
        productive = []
        for s in g.states:
            for c in g.calls:
                t = g.step(s, c)
                gain = sum(x.bit_count() for x in t) - sum(x.bit_count() for x in s)
                assert gain >= 0
                if s != t:
                    assert gain >= 1
                    productive.append(gain)
        b = 2 * n * (n-1)**2
        for a in range(n):
            assert 2 * (n-1)**2 * max(0, n-2) <= b
        bounds.append({'n': n, 'B': b, 'productive_bound': n*(n-1),
                       'directed_calls': len(g.calls), 'checked_transitions': len(g.states)*len(g.calls),
                       'minimum_positive_gain': min(productive) if productive else None})
    report['bounds'] = bounds
    g = models[3]
    sample = list(words(g.calls, 4))
    props = [F(a, b) for a in range(3) for b in range(3)]
    props += [And(F(0, 1), Not(F(1, 2))), Not(And(F(0, 2), F(2, 1)))]
    count = 0
    for a in range(3):
        observations = {g.view(a, w) for w in sample}
        checks = {v: g.possible_states_independent(a, v) for v in observations}
        for p in props:
            d = g.compile(K(a, p))
            for w in sample:
                expected = all(eval_prop(p, s) for s in checks[g.view(a, w)])
                assert d.accepts(w) == expected, (a, p, w)
                count += 1
    report['independent_depth_one_comparisons'] = count
    # Independent all-depth check for n=1,2: every agent observes every call.
    edge_checks = 0
    for n in (1, 2):
        m = models[n]
        fs = [F(a, b) for a in range(n) for b in range(n)]
        for _ in range(40):
            p = rng.choice(fs)
            fs.append(K(rng.randrange(n), p) if rng.randrange(2) else Not(p))
        def no_uncertainty(f, s):
            if f[0] == 'K': return no_uncertainty(f[2], s)
            if f[0] == 'not': return not no_uncertainty(f[1], s)
            return eval_prop(f, s)
        for f in fs:
            d = m.compile(f)
            for w in words(m.calls, 5):
                assert d.accepts(w) == no_uncertainty(f, m.run(w))
                edge_checks += 1
    report['n_one_two_exact_comparisons'] = edge_checks
    nested = [K(a, K(b, F(x, y))) for a in range(3) for b in range(3)
              for x, y in ((0, 1), (1, 2), (2, 0))]
    nested += [K(0, Not(K(1, F(2, 0)))),
               K(2, And(K(0, F(1, 2)), Not(K(1, F(0, 2))))),
               K(0, K(1, K(2, F(0, 1))))]
    for f in nested:
        g.compile(f)
    report['nested_formulas'] = len(nested)
    report['largest_minimized_formula_DFA'] = max(len(d.trans) for d in g.compiled.values())
    contractions = protected_count = semantic_checks = 0
    nontriple = None
    testwords = list(words(g.calls, 5))
    testwords += [tuple(rng.choice(g.calls) for _ in range(80)) for _ in range(100)]
    for w in testwords:
        v = g.normalize(w)
        assert len(v) <= 2*g.n*(g.n-1)**2
        assert g.run(w) == g.run(v)
        if v != w:
            contractions += 1
            for f in nested:
                assert g.compile(f).accepts(w) == g.compile(f).accepts(v), (f, w, v)
                semantic_checks += 1
        for a in range(3):
            v = g.normalize(w, a)
            k = sum(a in c for c in w)
            assert g.view(a, v) == g.view(a, w)
            assert len(v) <= k + 2*(g.n-1)**2*(g.n-2)
            if v != w:
                protected_count += 1
                for f in nested:
                    assert g.compile(f).accepts(w) == g.compile(f).accepts(v)
                    semantic_checks += 1
    report['normalization'] = {'histories': len(testwords), 'contracted': contractions,
                              'protected_contracted': protected_count,
                              'exact_semantic_comparisons': semantic_checks}
    # Attack two tempting but false simplifications with exact DFAs.
    for w in words(g.calls, 6):
        if nontriple is not None:
            break
        s = g.root
        previous = {}
        for i, c in enumerate(w):
            s = g.step(s, c)
            key = (c, s)
            if key in previous:
                v = w[:i] + w[i+1:]
                for f in nested:
                    if g.compile(f).accepts(w) != g.compile(f).accepts(v):
                        nontriple = {'word': w, 'deleted_index': i, 'shorter': v,
                                     'formula': f, 'truths': [g.compile(f).accepts(w),
                                                              g.compile(f).accepts(v)]}
                        break
            previous[key] = i
            if nontriple is not None:
                break
    report['two_call_deletion_counterexample'] = nontriple
    w, v = ((0,1),(0,2),(1,2)), ((0,2),(1,2),(0,1))
    f = K(0, F(1,2))
    assert g.run(w) == g.run(v)
    assert [g.compile(f).accepts(z) for z in (w,v)] == [False,True]
    report['same_situation_counterexample'] = {'words': [w,v], 'formula': f,
                                              'truths': [False,True]}
    # A terminal-only model would wrongly make outsider 0 know the hidden call 12.
    rules = [(Not(F(1,2)), (1,2))]
    full = terminal_language(g, rules, K(0,F(1,2)))
    assert not full['correct']
    report['unrestricted_knowledge_counterexample'] = full
    empty = terminal_language(g, [], F(0,1))
    loop = terminal_language(g, [(F(0,0),(0,1))], F(0,1))
    assert not empty['correct'] and loop['correct'] and loop['terminal_product_states'] == 0
    report['empty_protocol'] = empty
    report['no_terminal_execution'] = loop
    # Exhaustive assignment gadget: counts are independently predicted by recursion.
    gadget_counts = []
    for m in range(5):
        root = tuple(frozenset({i}) for i in range(3*m))
        seen, todo, terminal = {root}, [root], set()
        for s in todo:
            choices = []
            for i in range(m):
                x,t,fv = 3*i,3*i+1,3*i+2
                if t not in s[x] and fv not in s[x]:
                    choices += [(x,t),(x,fv)]
            if not choices:
                terminal.add(tuple(3*i+1 in s[3*i] for i in range(m)))
            for a,b in choices:
                u=list(s)
                u[a]=u[b]=s[a]|s[b]
                u=tuple(u)
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        assert len(terminal)==2**m and len(seen)==3**m
        # Every truth table on m<=3 variables: correctness equals tautology.
        tables_checked = 0
        if m<=3:
            assignments=list(product((False,True),repeat=m))
            for table in product((False,True),repeat=2**m):
                lookup=dict(zip(assignments,table))
                assert all(lookup[x] for x in terminal)==all(table)
                tables_checked+=1
        gadget_counts.append({'variables':m,'reachable_states':len(seen),
                              'terminal_assignments':len(terminal),'truth_tables':tables_checked})
    report['assignment_gadget']=gadget_counts
    # The PSPACE lower bound: an independent set-valued pruning implementation.
    pruning=0
    for w in words(models[4].calls,3):
        for a in range(4):
            prune_independent(4,w,a)
            pruning+=1
    extensions=0
    for m in range(1,9):
        n=m+2
        for i in range(m):
            for repetition in range(10):
                bits=[bool(rng.randrange(2)) for _ in range(i)]
                allowed=[0,1]+[token(j) for j,b in enumerate(bits) if b]
                h=tuple(tuple(rng.sample(allowed,2)) for _ in range(25))
                h+=tuple((i%2,token(j)) for j,b in enumerate(bits) if b)
                outsiders=[a for a in range(n) if a!=i%2]
                h+=tuple(tuple(rng.sample(outsiders,2)) for _ in range(35))
                for value in (False,True):
                    extend_assignment(m,i,h,value)
                    extensions+=1
    report['pruning']={'exhaustive_history_observer_pairs_n4':pruning,
                       'noisy_assignment_extensions':extensions,'max_variables':8}
    # Check the exact unbounded semantics of the one-variable QBF translation.
    m=1
    atom=F(1,token(0))
    matrices=[F(0,0),Not(F(0,0)),atom,Not(atom)]
    one_bit=[]
    for q in ('A','E'):
        for matrix in matrices:
            target=translate_qbf(1,q,matrix)
            actual=models[3].compile(target).accepts(())
            values=[]
            for bit in (False,True):
                h=extend_assignment(1,0,(),bit)
                values.append(eval_prop(matrix,models[3].run(h)))
            expected=all(values) if q=='A' else any(values)
            assert actual==expected
            one_bit.append({'quantifier':q,'matrix':matrix,'truth':actual,
                            'formula_nodes':size(target)})
    report['qbf_one_variable_exact_unbounded']=one_bit
    # Two alternating epistemic agents, two variables: every truth table and
    # quantifier prefix, evaluated by unbounded-history automata (n=4).
    exact_two=0
    for table in product((False,True),repeat=4):
        matrix=Not(F(0,0))
        for assignment,value in zip(product((False,True),repeat=2),table):
            if value:
                term=All([F(0,token(j)) if bit else Not(F(0,token(j)))
                          for j,bit in enumerate(assignment)])
                matrix=Or(matrix,term)
        for q in product('AE',repeat=2):
            target=translate_qbf(2,q,matrix)
            actual=models[4].compile(target).accepts(())
            values=list(table)
            for quant in reversed(q):
                values=[all(values[j:j+2]) if quant=='A' else any(values[j:j+2])
                        for j in range(0,len(values),2)]
            assert actual==values[0],(table,q)
            exact_two+=1
    report['qbf_two_variable_exact_unbounded']=exact_two
    # Independently inspect the polynomial translation size, including m=0.
    formula_sizes=[]
    for m in range(13):
        qs=list(product('AE',repeat=m)) if m<=6 else [tuple(rng.choice('AE') for _ in range(m)) for _ in range(20)]
        for q in qs:
            matrix=F(m%2,token(0)) if m else F(0,0)
            target=translate_qbf(m,q,matrix)
            assert size(target)==size(matrix)+(19*m*m-5*m)//2-2*q.count('E')
            assert m+2>=2
        formula_sizes.append({'variables':m,'quantifier_prefixes_checked':len(qs),
                              'agents':m+2,'maximum_added_nodes_bound':10*m*m})
    report['qbf_formula_size']=formula_sizes
    # All truth tables for up to three variables, every quantifier prefix.
    # The branching tree uses actual pruned gossip histories; the reference
    # evaluator instead reduces truth-table bits in integer index order.
    qbf_tables=0
    for m in range(4):
        leaves={}
        def build(h,i,prefix):
            if i==m:
                final,_=set_transcript(m+2,h)
                bits=tuple(token(j) in final[m%2] for j in range(m))
                assert bits==prefix
                leaves[prefix]=bits
                return
            for bit in (False,True):
                build(extend_assignment(m,i,h,bit),i+1,prefix+(bit,))
        build((),0,())
        assignments=list(product((False,True),repeat=m))
        for table in product((False,True),repeat=2**m):
            lookup=dict(zip(assignments,table))
            for q in product('AE',repeat=m):
                def witness_tree(i,prefix):
                    if i==m: return lookup[leaves[prefix]]
                    vals=[witness_tree(i+1,prefix+(bit,)) for bit in (False,True)]
                    return all(vals) if q[i]=='A' else any(vals)
                values=list(table)
                for quant in reversed(q):
                    values=[all(values[j:j+2]) if quant=='A' else any(values[j:j+2])
                            for j in range(0,len(values),2)]
                assert witness_tree(0,())==values[0]
                qbf_tables+=1
    report['qbf_truth_tables_and_prefixes']=qbf_tables
    # Integer bounds and graph counters, no floating point constants.
    for n in range(1,21):
        r=n*(n-1)
        b=2*n*(n-1)**2
        if r:
            exact=(r**(b+1)-1)//(r-1)
            if n <= 4:
                assert exact == sum(r**j for j in range(b+1))
            bound=(r+1)**(b+1)
            assert exact <= bound
            assert exact.bit_length() <= (b+1)*(r+1).bit_length()
    report['graph_count_bound_n_range']=[1,20]
    report['audit']='PASS: all executed assertions passed; computations do not replace the proofs'
    with open(args.output,'w') as out:
        json.dump(report,out,indent=2)
        out.write('\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
