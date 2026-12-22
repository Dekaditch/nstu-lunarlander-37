from train import *
import pygame
import sys

def demo(name,episode,show):
    with np.load(OUT/(name+".npz")) as f:
        w=[f[k] for k in f.files]
    env=gym.make("LunarLander-v2",render_mode="human" if show else "rgb_array")
    x,_=env.reset(seed=100000+episode)
    frames=[]
    total=0
    while True:
        if not show: frames.append(env.render())
        x,r,end,limit,_=env.step(int(policy(x,w)[1].argmax()))
        total+=r
        if end or limit: break
    if not show:
        frames.append(env.render())
        for i,k in enumerate([0,len(frames)//2,-1]):
            pygame.image.save(pygame.surfarray.make_surface(frames[k].swapaxes(0,1)),str(OUT/f"frame{i}.png"))
    env.close()
    print(name,episode,total)

if __name__=="__main__":
    demo(sys.argv[1],int(sys.argv[2]),True)
