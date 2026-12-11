"""Exact rational checks of regrouping, coalitional, and deduplication examples."""
from fractions import Fraction as Q
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
def lower(values):
    a = sorted(values)
    return a[(len(a)-1)//2]
def cost(x, centres):
    return min(abs(x-y) for y in centres)
def regroup(reports):
    initial = [lower(reports[:2]), lower(reports[2:])]
    groups = [[], []]
    for i, x in enumerate(reports):
        k = min(range(2), key=lambda k: (abs(x-initial[k]), k))
        groups[k].append(i)
    # Retain preliminary centres for empty groups; no empties/ties in the witness.
    final = [lower([reports[i] for i in g]) if g else initial[k] for k,g in enumerate(groups)]
    return initial, groups, final
x = list(map(Q, [0,4,"5.5",10,10]))
truth = regroup(x)
r = x.copy(); r[2] = Q("4.9")
deviation = regroup(r)
assert truth[0] == deviation[0] == [Q(0), Q(10)]
assert truth[2] == [Q(0), Q(10)] and deviation[2] == [Q(4), Q(10)]
assert cost(x[2],truth[2]) == Q("4.5") and cost(x[2],deviation[2]) == Q("1.5")
y = list(map(Q,[0,2,10,0,8,10]))
old = [lower(y[:3]),lower(y[3:])]
z = y.copy();z[2]=Q(0);z[3]=Q(10)
new = [lower(z[:3]),lower(z[3:])]
assert old==[Q(2),Q(8)] and new==[Q(0),Q(10)]
assert [cost(y[i],old) for i in [2,3]]==[Q(2),Q(2)]
assert [cost(y[i],new) for i in [2,3]]==[Q(0),Q(0)]
d=[Q(0),Q(1,2),Q(1,2)]; d0=lower(set(d))
e=d.copy();e[1]=Q(1);d1=lower(set(e))
assert d0==0 and d1==Q(1,2)
record={"passed":True,"arithmetic":"exact rational",
 "regrouping":{"truth_preliminary":truth[0],"deviation_preliminary":deviation[0],
 "truth_final":truth[2],"deviation_final":deviation[2],
 "deviation_groups_one_based":[[i+1 for i in g] for g in deviation[1]],
 "true_agent3_costs":[cost(x[2],truth[2]),cost(x[2],deviation[2])]},
 "coalition":{"truth_facilities":old,"deviated_facilities":new,"members":[3,4],
 "true_costs_before":[Q(2),Q(2)],"true_costs_after":[Q(0),Q(0)]},
 "deduplication":{"truth_output":d0,"deviated_output":d1,"true_costs":[Q(1,2),Q(0)]}}

print(json.dumps(record,indent=2,default=str))
