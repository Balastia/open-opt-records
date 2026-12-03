# SPDX-License-Identifier: MIT
# Author: @guillaume-ottolini
# Parent node: none
import json, random, sys, time
import rectpack

inst = json.load(open('work/instance.json'))
pieces = inst['pieces']
W = inst['W']; H = inst['H']
N = len(pieces)
t_end = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else time.time() + 60

def attempt(seed):
    rng = random.Random(seed)
    order = list(range(N))
    rng.shuffle(order)
    
    mode = rng.randrange(4)
    if mode == 0:
        order.sort(key=lambda i: -pieces[i]['width']*pieces[i]['height'])
    elif mode == 1:
        order.sort(key=lambda i: -max(pieces[i]['width'], pieces[i]['height']))
    elif mode == 2:
        order.sort(key=lambda i: -min(pieces[i]['width'], pieces[i]['height']))

    algos = [rectpack.MaxRectsBssf, rectpack.MaxRectsBlsf, rectpack.MaxRectsBaf,
             rectpack.MaxRectsBl]
    algo = algos[rng.randrange(len(algos))]
    packer = rectpack.newPacker(rotation=True, pack_algo=algo)
    for _ in range(6):
        packer.add_bin(W, H)
    for i in order:
        packer.add_rect(pieces[i]['width'], pieces[i]['height'], i)
    packer.pack()
    rects = packer.rect_list()
    if len(rects) == N:
        return rects
    return None

best = 0
start = time.time()
seed = 0
while time.time() < t_end:
    seed += 1
    r = attempt(seed)
    if r is not None:
        placements = []
        for b, x, y, w, h, rid in r:
            p = pieces[rid]
            rotated = (w == p['height'] and h == p['width'] and p['width'] != p['height'])
            placements.append({'piece_id': rid, 'bin_index': b, 'x': x, 'y': y,
                               **({'rotated': 1} if rotated else {})})
        json.dump({'placements': placements}, open('work/sol.json', 'w'), indent=2)
        print('FOUND seed', seed, 'bins', len(set(p['bin_index'] for p in placements)))
        sys.exit(0)
    if seed % 200 == 0:
        print('seed', seed, 'elapsed', round(time.time()-start, 1), flush=True)
print('none')
