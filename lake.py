import gymnasium as gym
import numpy as np
env=gym.make("FrozenLake-v1",is_slippery=True)
q=np.zeros((16,4))
rng=np.random.default_rng(37)
for t in range(5000):
    s,_=env.reset(seed=t)
    while True:
        a=int(rng.integers(4) if rng.random()<max(.1,1-t/3500) else q[s].argmax())
        y,r,end,limit,_=env.step(a)
        q[s,a]+=.1*(r+.99*(not end)*q[y].max()-q[s,a])
        s=y
        if end or limit: break
for random in [True,False]:
    wins=steps=0
    for i in range(1000):
        s,_=env.reset(seed=5000+i)
        while True:
            s,r,end,limit,_=env.step(int(rng.integers(4) if random else q[s].argmax()))
            wins+=r
            steps+=1
            if end or limit: break
    print(random,wins,steps/1000)
env.close()
