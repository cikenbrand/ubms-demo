"""Conservative V5 instance proposals from an intact, native-resolution U-Net mask."""
import heapq
import math

import cv2 as cv
import numpy as np

from .detectors import mask_hit


MAX_ADDITIONAL = 100
_NEIGHBOURS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


def _compact(part):
    """Require a filled, nearly convex silhouette. Never fill holes to improve a score."""
    contours, _ = cv.findContours(part, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return False
    c = contours[0]
    area = cv.contourArea(c)
    a, b = cv.minAreaRect(c)[1]
    return (0 < area <= .94*a*b and min(a,b) >= .46*max(a,b)
            and area >= .90*cv.contourArea(cv.convexHull(c))
            and 4*math.pi*area >= .58*cv.arcLength(c, True)**2
            and cv.countNonZero(part) >= .85*area)


def _peaks(distance, minimum):
    # Collapse maxima on a flat ridge. Shallow saddles are ambiguous, while
    # distinct lobes have a neck below 80% of the smaller peak radius.
    local = cv.dilate(distance, np.ones((5,5), np.uint8))
    maxima = (distance == local) & (distance >= max(2.5, .28*minimum, .42*distance.max()))
    n, labels, stats, _ = cv.connectedComponentsWithStats(maxima.astype(np.uint8))
    if n > 18:
        return []
    peaks = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        patch = np.s_[y:y+h, x:x+w]
        _, radius, _, (dx,dy) = cv.minMaxLoc(distance[patch], mask=np.uint8(labels[patch]==i))
        peaks.append((radius, int(y+dy), int(x+dx)))
    seeds = []
    for radius, y, x in sorted(peaks, reverse=True):
        if seeds:
            _, cores = cv.connectedComponents(np.uint8(distance >= .92*radius))
            if any(cores[py,px] == cores[y,x] for py,px in seeds):
                continue
            _, cores = cv.connectedComponents(np.uint8(distance >= .8*radius))
            if any(cores[py,px] == cores[y,x] for py,px in seeds):
                return []
        seeds.append((y,x))
        if len(seeds) > 4:
            return []
    return seeds


def _watershed(part, distance, seeds):
    """Marker watershed of negative distance with a foreground-only priority queue.
    The zero border around the crop is never queued. Resolve ties by arrival order.
    """
    labels = np.zeros_like(part)
    queue = []
    order = 0
    for i, (y,x) in enumerate(seeds, 1):
        labels[y,x] = i
        heapq.heappush(queue, (-float(distance[y,x]), order, y, x))
        order += 1
    while queue:
        level, _, y, x = heapq.heappop(queue)
        for dy,dx in _NEIGHBOURS:
            yy,xx = y+dy,x+dx
            if part[yy,xx] and not labels[yy,xx]:
                labels[yy,xx] = labels[y,x]
                heapq.heappush(queue, (max(level,-float(distance[yy,xx])), order, yy, xx))
                order += 1
    return [np.uint8(labels==i) for i in range(1,len(seeds)+1)]


def _parts(part, minimum, min_area):
    if part.size > 65536:
        return []
    distance = cv.distanceTransform(part, cv.DIST_L2, 5)
    peaks = _peaks(cv.GaussianBlur(distance, (5,5), 1), minimum)
    if len(peaks) == 1:
        return [part] if _compact(part) else []
    if not peaks or cv.countNonZero(part) < 2*min_area:
        return []
    pieces = _watershed(part, distance, peaks)
    return pieces if all(_compact(p) for p in pieces) else []


def separate_bubbles(mask, probability, blocked, minimum, threshold):
    """Preserve the entire mask for the second pass, including any rejected tracks."""
    height, width = mask.shape
    min_area = max(28, math.ceil(math.pi*minimum**2/4))
    max_d = max(44, min(180, min(height,width)*.10))
    max_area = math.pi*max_d**2/4
    if min_area > max_area:
        return []
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    ids = np.flatnonzero((stats[:,4] >= min_area) & (stats[:,4] <= 4*max_area))
    guard = cv.dilate(blocked, np.ones((5,5), np.uint8))
    found = []
    for idx in ids[np.argsort(-stats[ids,4], kind='stable')]:
        if not idx:
            continue
        x,y,w,h,area = map(int,stats[idx])
        if (x < 1 or y < 1 or x+w >= width or y+h >= height or
                max(w,h) > 3*max_d or area < .32*w*h or min(w,h) < 5):
            continue
        roi = np.s_[y-1:y+h+1,x-1:x+w+1]
        part = np.uint8(labels[roi] == idx)
        # Test before subtraction so residuals beside a YOLO hit or diver
        # do not become new objects.
        if cv.countNonZero(cv.bitwise_and(part, guard[roi])):
            continue
        margin = max(16, round(math.sqrt(area)))
        near = mask[max(0,y-margin):y+h+margin, max(0,x-margin):x+w+margin]
        if cv.countNonZero(near)-area > .22*(near.size-area):
            continue
        pieces = _parts(part, minimum, min_area)
        if not pieces or len(found)+len(pieces) > MAX_ADDITIONAL:
            continue
        # Accept a group only if every basin is measurable. This avoids leaving
        # arbitrary partial shapes when one lobe is tiny or uncertain.
        candidates = []
        for piece in pieces:
            if not min_area <= cv.countNonZero(piece) <= max_area:
                break
            mean = cv.mean(probability[roi], mask=piece)[0]
            if mean < threshold + .30*(1-threshold):
                break
            hit = mask_hit(piece, mean, minimum)
            if hit is None:
                break
            hit['origin'] = 'component' if len(pieces)==1 else 'watershed'
            hit['x'] = round(hit['x']+x-1, 2)
            hit['y'] = round(hit['y']+y-1, 2)
            for ring in [hit['outline'], *hit.get('extra_outlines',[])]:
                for point in ring:
                    point[0] += x-1
                    point[1] += y-1
            candidates.append(hit)
        else:
            found.extend(candidates)
            if len(found) == MAX_ADDITIONAL:
                break
    return found
