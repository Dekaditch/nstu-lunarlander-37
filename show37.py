from train import *
import pygame as pg

def main():
    pg.display.init()
    pg.font.init()
    screen=pg.display.set_mode((900,660))
    pg.display.set_caption("РГЗ 37   |   LunarLander-v2   |   REINFORCE")
    font=pg.font.SysFont("segoeui",22)
    clock=pg.time.Clock()
    with np.load(OUT/"2x64_22.npz") as f:
        w=[f[k] for k in f.files]
    env=gym.make("LunarLander-v2",render_mode="rgb_array")
    restart=True
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE:
                env.close()
                pg.quit()
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_SPACE: paused=not paused
                if e.key==pg.K_r: restart=True
        if restart:
            x,_=env.reset(seed=100018)
            total=steps=wait=0
            restart=done=paused=False
        if not paused and not done:
            x,r,end,limit,_=env.step(int(policy(x,w)[1].argmax()))
            total+=r
            steps+=1
            done=end or limit
        if done and not paused:
            wait+=1
            restart=wait>=120
        if not paused:
            frame=pg.surfarray.make_surface(env.render().swapaxes(0,1))
            screen.blit(pg.transform.scale(frame,(900,600)),(0,0))
        screen.fill((16,38,53),(0,600,900,60))
        status="Пауза" if paused else "Повтор через 4 с" if done else "Полёт"
        screen.blit(font.render(f"  2×64   |   Шаг {steps}   |   Награда {total:.2f}   |   {status}",True,"white"),(10,613))
        screen.blit(font.render("Пробел — пауза    R — заново    Esc — выход",True,(132,224,202)),(458,613))
        pg.display.flip()
        clock.tick(30)
if __name__=="__main__": main()
