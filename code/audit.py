#!/usr/bin/env python3
"""Separate audit: set-valued reachability and two execution constructions.

The exact epistemic DFA evaluator is imported from explore.py. The normalized
history execution graph here is compared to the evaluator's independent DFA
product execution graph, so this specifically checks the reachability step.
"""
import json
from collections import deque
from itertools import permutations
from explore import Gossip, F, K, Not, And, terminal_language


def situations(n):
    initial=tuple(frozenset({a}) for a in range(n))
    todo,seen=deque([initial]),{initial}
    alphabet=list(permutations(range(n),2))
    while todo:
        state=todo.popleft()
        for a,b in alphabet:
            successor=list(state)
            successor[a]=successor[b]=state[a].union(state[b])
            successor=tuple(successor)
            if successor not in seen:
                seen.add(successor)
                todo.append(successor)
    return seen


def normalized_execution_graph(g,rules,goal):
    queue,seen=deque([()]),{()}
    terminals=bad=0
    gs=[(g.compile(f),c) for f,c in rules]
    target=g.compile(goal)
    while queue:
        word=queue.popleft()
        enabled={c for d,c in gs if d.accepts(word)}
        if not enabled:
            terminals+=1
            bad+=not target.accepts(word)
        for call in enabled:
            successor=g.normalize(word+(call,))
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return {'normal_vertices':len(seen),'terminal_vertices':terminals,
            'bad_vertices':bad,'correct':bad==0}


def main():
    report={}
    counts=[]
    for n in range(1,5):
        independent=situations(n)
        model=Gossip(n)
        converted={tuple(frozenset(b for b in range(n) if mask&(1<<b))
                         for mask in state) for state in model.states}
        assert independent==converted
        counts.append(len(independent))
    report['independent_secret_state_counts']=counts
    g=Gossip(3)
    cases=[
        ('empty_false',[],F(0,1)),
        ('infinite_no_terminals',[(F(0,0),(0,1))],Not(F(0,0))),
        ('one_hidden_call',[(Not(F(1,2)),(1,2))],K(0,F(1,2))),
        ('unreachable_bad_deadlock',[(And(Not(F(0,1)),Not(F(1,2))),(0,1))],F(0,1)),
        ('independent_choices',[(And(Not(F(0,1)),Not(F(0,2))),(0,1)),
                                (And(Not(F(0,1)),Not(F(0,2))),(0,2))],
                               Not(And(F(0,1),F(0,2)))),
        ('epistemic_guards',[(Not(K(0,F(1,2))),(0,1)),
                             (Not(K(1,F(0,2))),(1,2))],
                            And(F(0,2),F(1,2))),
        ('nested_guards',[(Not(K(0,K(1,F(2,0)))),(0,2)),
                          (Not(K(2,K(1,F(0,2)))),(1,2))],K(1,F(0,2)))
    ]
    comparisons=[]
    for name,rules,goal in cases:
        a=normalized_execution_graph(g,rules,goal)
        b=terminal_language(g,rules,goal)
        assert a['correct']==b['correct'],name
        assert bool(a['terminal_vertices'])==bool(b['terminal_product_states']),name
        comparisons.append({'case':name,'normalization_graph':a,'regular_product_graph':b})
    report['execution_graph_comparisons']=comparisons
    unreachable_guard=And(Not(F(0,1)),Not(F(1,2)))
    assert not g.compile(unreachable_guard).accepts(((1,2),))
    assert not g.compile(F(0,1)).accepts(((1,2),))
    report['unreachable_deadlock_witness']={'word':[[1,2]],'guard':False,'goal':False,
                                           'only_protocol_call':[0,1]}
    report['audit']='PASS: separate set-state enumeration and all seven graph comparisons'
    with open('audit.json','w') as out:
        json.dump(report,out,indent=2)
        out.write('\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
