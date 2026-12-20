"""Four complete routes (flag included) for every training level; the hidden and validation levels are refused."""
import json,time
from multiprocessing import Pool
from explore_levels import find_path,reaches_flag
L="1-1 1-2 1-3 3-2 5-1 5-2 6-1 6-2 7-1 8-2 8-3".split()
assert not set(L)&{"1-4","2-1","3-1","4-1"}
if __name__=="__main__":
    t=time.time();out={}
    with Pool(6) as p:
        for l,a in p.imap_unordered(find_path,[(l,s) for s in range(4) for l in L]):
            ok=a is not None and reaches_flag(l,a)
            print(round(time.time()-t),l,len(a) if a else None,ok,flush=True)
            if ok:out.setdefault(l,[]).append({"actions":a})
    json.dump(out,open("routes.json","w"));print({l:len(out.get(l,[])) for l in L})
