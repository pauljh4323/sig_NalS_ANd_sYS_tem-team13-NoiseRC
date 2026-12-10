
"""MP-SENet standalone on v5hu (400 clips) for base DNS, CTRL fine-tune, HU fine-tune; CPU, 1 thread/worker.
Saves float32 raw outputs (before int16 quantisation) per model to eval/mp_<name>_v5hu_f32.npy and scores to eval/mp_v5hu_scores.csv.
score = peak 0.9 -> int16 -> pesq WB (same as every other number)."""
import sys, time, os, numpy as np, torch
from multiprocessing import Pool
FC="/content/drive/MyDrive/deep_learning_noise_reduction_challenge/for_claude"
DR=f"{FC}/colab/results/37_hu_input_ft"; REPO="/content/team_p2"
sys.path.insert(0, REPO)
MODELS={"base":f"{REPO}/weights/mpsenet_dns.pt","ctrl":"/content/mpw/ctrl.pt","hu":"/content/mpw/hu.pt"}
A=None
def init():
    global A
    torch.set_num_threads(1)
    A=np.load(f"{FC}/colab/results/34_v5_hu/v5hu_int16.npy",mmap_mode="r")
def job(a):
    name,i=a
    from src.nrc.ext import mpsenet
    x=np.asarray(A[i,0],np.float64)/32768.0
    y=mpsenet.enhance(x,MODELS[name],quantize=False).astype(np.float32)
    return name,i,y
def score(y,ref):
    from pesq import pesq
    y=np.nan_to_num(y.astype(np.float64)); pk=np.abs(y).max()
    y=y*(0.9/pk) if pk>0 else y
    return pesq(16000,ref,np.clip(np.round(y*32768),-32768,32767).astype(np.int16).astype(np.float64)/32768.0 if False else np.clip(np.round(y*32768),-32768,32767),"wb")
if __name__=="__main__":
    A0=np.load(f"{FC}/colab/results/34_v5_hu/v5hu_int16.npy",mmap_mode="r"); n=len(A0)
    refs=[np.asarray(A0[i,1],np.float64) for i in range(n)]
    out={k:np.zeros((n,48000),np.float32) for k in MODELS}
    tasks=[(k,i) for i in range(n) for k in MODELS]
    t0=time.time(); done=0
    with Pool(11,initializer=init) as p:
        for name,i,y in p.imap_unordered(job,tasks,chunksize=4):
            out[name][i]=y[:48000] if len(y)>=48000 else np.pad(y,(0,48000-len(y))); done+=1
            if done%100==0: print(done,len(tasks),round(time.time()-t0),flush=True)
    import pandas as pd
    rows=[]
    for k in MODELS:
        np.save(f"{DR}/eval/mp_{k}_v5hu_f32.npy",out[k])
    print("saved outputs",round(time.time()-t0),flush=True)
    with Pool(11) as p:
        for k in MODELS:
            sc=p.starmap(score,[(out[k][i],refs[i]) for i in range(n)])
            rows.append(pd.DataFrame({"model":k,"i":range(n),"pesq":sc}))
            print(k,"v5hu PESQ",round(float(np.mean(sc)),4),flush=True)
    pd.concat(rows).to_csv(f"{DR}/eval/mp_v5hu_scores.csv",index=False)
    print("EVAL_DONE",round(time.time()-t0),flush=True)
