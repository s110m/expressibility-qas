"""Size-only baseline (IEEE Access round 2, Reviewer 2): random circuits at the
exact parameter counts expressibility-guided ES selected (seeds 200/201/202).
Rejection sampling from the uniform prior over the genome; no score is read.
Drawn once, before any of these circuits is trained."""
import json, random
SIZES = {57: 200, 84: 201, 99: 202}
rng = random.Random(20261228)
def n_params(a): return 3 * sum(a[:2 * a[16]])
out, seen = [], set()
for size, seed in SIZES.items():
    k = tries = 0
    while k < 3:
        tries += 1
        a = [rng.randint(1, 4) for _ in range(16)] + [rng.randint(1, 8)]
        expressed = (a[16], tuple(a[:2 * a[16]]))
        if n_params(a) != size or expressed in seen: continue
        seen.add(expressed); k += 1
        out.append(dict(tag=f'sizerand_p{size:03d}_d{k}', n_params=size, matched_search_seed=seed, arch=a))
    print(size, 'accepted 3 of', tries)
json.dump(out, open('size_baseline/archs.json', 'w', newline='\n'), indent=1)
for o in out: print(o['tag'], 'blocks', o['arch'][16], o['arch'])
