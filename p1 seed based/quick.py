import sys, time, numpy as np
from graphmatch import *
import sys
R=sys.argv[1] if len(sys.argv)>1 else "../student/seed_based/train/"
if not R.endswith("/"): R+="/"
for name in ["erdos_renyi_easy_00","stochastic_block_medium_00","preferential_attachment_hard_00","erdos_renyi_hard_00"]:
    inst=load_instance(R+name)
    for strat in ["random","degree"]:
        sa,sb=load_seeds(inst,strat,"05")
        t=time.time(); m,c,_=match_baseline(inst,sa,sb); rb=evaluate(inst,np.arange(len(m)),m[np.arange(len(m))],sa)
        m,c,_=match_seeded(inst,sa,sb); rs=evaluate(inst,np.arange(len(m)),m,sa)
        print(name,strat,"base F1 %.3f"%rb["f1"],"seeded F1 %.3f unseedR %.3f"%(rs["f1"],rs["unseeded_recall"]),"%.1fs"%(time.time()-t))
