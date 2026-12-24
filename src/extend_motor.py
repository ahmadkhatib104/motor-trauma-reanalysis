"""Exploratory MOTOR analyses. Usage: python extend_motor.py PATH_TO_DTA NEW_OUTPUT_DIR
Python 3.10+ with pandas. No participant-level data are written.
"""
import csv, sys, hashlib, math
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import pandas as pd

def run(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != '01136a9e9ef177dd175f5f260b71eba365379c736ab9a8d80bb36135cbd1a064':
        raise ValueError("Expected unmodified public MOTOR version 1 Stata file")
    df = pd.read_stata(source, convert_categoricals=False)
    output.mkdir(parents=True, exist_ok=False)

    def save(name, head, rows):
        with (output / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(head.split())
            writer.writerows(rows)

    def counts(data):
        table = pd.crosstab(data.hospital, data.injury_outcome)
        return [tuple(int(table.loc[i,j]) for j in (1,2,4)) for i in range(1,7)]

    def arm(sites, pooled=False, complete=False):
        numer = [d for s,d,l in sites]
        denom = [s+d+(l if complete else 0) for s,d,l in sites]
        if pooled:
            return F(sum(numer), sum(denom))
        return sum(F(x,y) for x,y in zip(numer,denom))/len(sites)

    # Each possible extra death adds 1/(3*n_h) to its arm. For each total,
    # the largest possible sum takes the largest increments first, and
    # the smallest sum takes the smallest. The increments respect site capacity.
    sites = counts(df)
    assert sites == [(166,15,8),(112,6,22),(155,3,14),(112,28,26),(138,21,24),(122,9,22)]
    tr, co = sites[:3], sites[3:]
    def limits(group):
        unit = sorted(F(1,3*(s+d+l)) for s,d,l in group for _ in range(l))
        base = arm(group, complete=True)
        return [(base+sum(unit[:i]), base+sum(unit[::-1][:i])) for i in range(len(unit)+1)]

    ts, cs = limits(tr), limits(co)
    rows, curve = [], []
    for j,(cl,ch) in enumerate(cs):
        for i,(tl,th) in enumerate(ts):
            curve.append((i,j,float(100*(tl-ch)),float(100*(th-cl))))
        for target in (-5,-2,0):
            some = next((i for i,(tl,th) in enumerate(ts) if th-cl >= F(target,100)), None)
            every = next((i for i,(tl,th) in enumerate(ts) if tl-ch >= F(target,100)), None)
            pool = next((i for i in range(45) if F(24+i,501)-F(58+j,502)>=F(target,100)),None)
            rows.append((j,target,some,every,pool))
    save("S14_thresholds.csv","control_deaths target_pp first_possible first_guaranteed pooled_threshold",rows)
    save("S15_extremes.csv","training_deaths control_deaths minimum_pp maximum_pp",curve)
    allocations = []
    for idx in combinations(range(6),3):
        a = [sites[i] for i in idx]
        b = [sites[i] for i in range(6) if i not in idx]
        allocations.append(("/".join(str(i+1) for i in idx),arm(a)-arm(b),arm(a,True)-arm(b,True)))
    obs, obs_p = allocations[0][1:]
    save("S16_hospital_permutations.csv","training_sites equal_pp pooled_pp equal_tail pooled_tail",
         [(ids,float(100*x),float(100*y),int(abs(x)>=abs(obs)),int(abs(y)>=abs(obs_p))) for ids,x,y in allocations])
    head = df.headinjury.eq(1)
    anyflag = head | df.musculoskeletalinjury.eq(1)
    age = df.age.between(2,80)
    checks = []
    for name,mask in [('all',df.hospital.notna()),('age',age),('either_flag',anyflag),('age_and_either_flag',age & anyflag),('head_flag',head)]:
        t = counts(df[mask])
        checks.append((name,int(mask.sum()),sum(s+d for s,d,l in t),sum(d for s,d,l in t),
                       float(100*(arm(t[:3])-arm(t[3:])))))
    save("S17_coding_checks.csv","restriction enrolled known deaths equal_pp",checks)
    missing = []
    for group in (1,2):
        for status in (0,1):
            g = df[(df.hospital_cat==group)&(df.headinjury==status)]
            missing.append((group,status,len(g),*(int((g.injury_outcome==j).sum()) for j in (1,2,4)),int(g.total_gcs.isna().sum())))
    save("S18_flag_by_arm.csv","arm head_flag enrolled survived died lost missing_gcs",missing)
    a,b,c,d = [sum(t[i] for t in sub) for sub in (tr,co) for i in (1,0)]
    x2 = (a+b+c+d)*(a*d-b*c)**2/((a+b)*(c+d)*(a+c)*(b+d))
    # Two-sided t(4) tail for the ratio of the printed coefficient to its SE.
    t = abs(-0.24 / 0.06)
    z = t / math.sqrt(t*t+4)
    save("S19_reference_checks.csv","diagnostic value",[
        ("Pearson_chisq_1df",x2),("Pearson_independence_P",math.erfc(math.sqrt(x2/2))),
        ("printed_ratio_abs",t),("printed_ratio_t4_P",1-1.5*z+0.5*z**3),
        ("printed_ratio_normal_P",math.erfc(t/math.sqrt(2))),
        ("raw_code_mean_difference_not_mortality",float(F(b+2*a+4*44,501)-F(d+2*c+4*72,502)))])
if __name__=="__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
