"""The 45 (tag, device, run dir) pairs of the combined table; excludes the largest circuit."""
S='runs/mnist.four0123.train.searched.scratch'
L='noise.opt2.setting0.u3cu3_s0.ldiff_blkexpand.blk8s1.1.1_diff7_chu3_sta40_seed42'
BACK={'quito':'FakeQuitoV2','belem':'FakeBelemV2','athens':'FakeAthensV2'}
def pairs():
    for d in BACK:
        for p in ('057','084','099'):
            for i in (1,2,3): yield f'sizerand_p{p}_d{i}',d,f'{S}.athens.{L}_sizerand_p{p}_d{i}'
        for s in (200,201,202): yield f'express_{s}',d,f'{S}.athens.{L}_from-search{s}'
        for s in (100,101,102): yield f'super_{s}',d,f'{S}.{d}.{L}_from-search{s}'
if __name__=='__main__':
    for t,d,r in pairs(): print(t,d,BACK[d],r)
