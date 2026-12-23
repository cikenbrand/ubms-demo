"""Short-term motion association from UBMS V5.1."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    """Global assignment gated by size and predicted centroid, with two missed samples."""
    def __init__(self):
        self.last = {}
        self.serial = 0

    def step(self, index, hits):
        active = {k:v for k,v in self.last.items() if index-v[0] <= 3}
        ids = list(active)
        cost = np.full((len(ids), len(hits)), 1000.)
        for i, (last, prev, vx, vy) in enumerate(active.values()):
            dt = index-last
            for j, hit in enumerate(hits):
                dist = math.hypot(hit['x']-prev['x']-vx*dt, hit['y']-prev['y']-vy*dt)
                size = abs(math.log(hit['diameter']/prev['diameter']))
                gate = max(30, prev['diameter']*1.5)*math.sqrt(dt)
                if size < .77 and dist < gate:
                    cost[i,j] = dist/gate + .55*size + .075*(dt-1)
        matches = {j:ids[i] for i,j in zip(*linear_sum_assignment(cost)) if cost[i,j]<100}
        for j, hit in enumerate(hits):
            if j in matches:
                tid = matches[j]
                last, p, vx, vy = active[tid]
                vx = .35*vx + .65*(hit['x']-p['x'])/(index-last)
                vy = .35*vy + .65*(hit['y']-p['y'])/(index-last)
            else:
                self.serial += 1
                tid, vx, vy = self.serial, 0., 0.
            hit['track'] = tid
            active[tid] = (index, hit, vx, vy)
        self.last = active
