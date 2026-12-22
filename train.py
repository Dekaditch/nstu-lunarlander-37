"""REINFORCE для LunarLander-v2. Запуск из каталога проекта."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
import gymnasium as gym
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from csv import writer

OUT=Path("results")
N=300
def policy(x,w):
    layers=[x]
    for a,b in zip(w[::2],w[1::2]):
        z=layers[-1]@a+b
        layers.append(np.tanh(z))
    p=np.exp(z-z.max(axis=-1,keepdims=True))
    return layers[:-1],p/p.sum(axis=-1,keepdims=True)

def train(cfg):
    depth,width,seed=cfg
    name=f"{depth}x{width}_{seed}"
    rng=np.random.default_rng(seed)
    sizes=[8]+[width]*depth+[4]
    w=[]
    for i,j in zip(sizes,sizes[1:]):
        w.extend([rng.normal(0,np.sqrt(2/(i+j)),(i,j)),np.zeros(j)])
    m=[0]*len(w)
    v=m.copy()
    env=gym.make("LunarLander-v2")
    with open(OUT/(name+".csv"),"w",newline="") as file:
        log=writer(file)
        log.writerow(["phase","episode","reward","steps"])
        for t in range(1,N+21):
            test=t>N
            x,_=env.reset(seed=100000+t-N if test else seed*1000+t)
            states,actions,rewards=[],[],[]
            while True:
                p=policy(x,w)[1]
                a=int(p.argmax() if test else np.searchsorted(p.cumsum(),rng.random()).clip(0,3))
                states.append(x)
                actions.append(a)
                x,r,end,limit,_=env.step(a)
                rewards.append(r)
                if end or limit: break
            log.writerow(["test" if test else "train",t-N if test else t,sum(rewards),len(actions)])
            if test: continue
            # Дисконтированная награда от текущего шага до конца эпизода
            g=np.zeros(len(actions))
            tail=0
            for k in reversed(range(len(g))):
                tail=rewards[k]+.99*tail
                g[k]=tail
            g=(g-g.mean())/(g.std()+1e-8)
            h,p=policy(np.array(states),w)
            delta=(np.eye(4)[actions]-p)*g[:,None]/len(g)
            grad=[]
            for j in reversed(range(len(h))):
                grad[0:0]=[h[j].T@delta,delta.sum(0)]
                if j: delta=(delta@w[2*j].T)*(1-h[j]**2)
            # Adam, подъём по градиенту
            for j,d in enumerate(grad):
                m[j]=.9*m[j]+.1*d
                v[j]=.999*v[j]+.001*d*d
                w[j]+=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    env.close()
    np.savez(OUT/name,*w)
    print(name,flush=True)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(train,product([1,2],[32,64],[11,22])))
