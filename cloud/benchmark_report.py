"""Render a private local report using aggregate benchmark results only."""
import json
from pathlib import Path
from statistics import median


def report(data):
    rows = data['results']
    ref = rows['torch1']
    names = {'torch1': 'PyTorch 1', 'torch4': 'PyTorch 4', 'torch8': 'PyTorch 8',
             'trt4': 'TensorRT 4', 'trt8': 'TensorRT 8'}
    n = data['frames']
    lines = [
        '# UBMS V5.1 on Modal L40S',
        '',
        f"{data['device']} · 4 CPU cores · 12 GiB host RAM · PyTorch {data['torch']} · "
        f"TensorRT {data['trt']} · Ultralytics {data['ultralytics']}",
        '',
        'The reference is V5.1 Hybrid processing one frame at a time. '
        'All configurations use the same checkpoints and thresholds. The number after each runtime is its batch size. '
        'The timings below exclude network transfer, engine compilation and container startup.',
        '',
        '## Backend timing on the same synthetic clip',
        '',
        f"{n} frames at {data['width']} × {data['height']}, {data['fps']} fps. "
        'Each run decodes the H.264 video, detects bubbles, excludes people and reef texture, '
        'tracks, measures, encodes a review MP4 and produces the mask archive and JSON. '
        'The model column times the three neural network forwards alone.',
        '',
        '| Mode | Runs in seconds | Median | FPS | Time saved | Speedup | Model ms/frame |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for key, row in rows.items():
        runs = ', '.join(f'{s:.3f}' for s in row['seconds'])
        lines.append(f"| {names[key]} | {runs} | {row['median_s']:.3f} s | {row['fps']:.2f} | "
                     f"{row['time_saved_pct']:.2f}% | {ref['median_s']/row['median_s']:.3f}× | "
                     f"{median(row['forward_ms_per_frame']):.3f} |")
    if 'rov' in ref:
        lines.extend([
            '', '## Detector timing on real ROV frames', '',
            'The 21 PNGs were decoded before timing. Each run covers detection, masks, exclusion and '
            'bubble separation on individual images. This test omits tracking and video export.', '',
            '| Mode | Runs in seconds | Median | Time saved |',
            '|---|---|---:|---:|',
        ])
        for key, row in rows.items():
            times = row['rov_detection_seconds']
            runs = ', '.join(f'{s:.3f}' for s in times)
            saved = 100*(1-median(times)/median(ref['rov_detection_seconds']))
            lines.append(f'| {names[key]} | {runs} | {median(times):.3f} s | {saved:.2f}% |')
    for category, title, desc in [
        ('rov', 'Held-out ROV accuracy', '21 frames from one recording with 24 reference masks. '
         'Results are before the minimum track length filter. A single extra match changes recall by 4.17 percentage points.'),
        ('synthetic', 'Synthetic clip accuracy', 'Analysed after the two-frame tracking filter. '
         'The targets are visible filled ellipses with an equivalent diameter of at least 18 px. '
         'Synthetic performance cannot establish accuracy on other dives.')
    ]:
        if category not in ref:
            continue
        lines.extend(['', '## '+title, '', desc, '',
                      '| Mode | TP | FP | FN | Precision | Recall | F1 | Δ F1 (pp) | Diameter MAE | Union Dice |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for key, row in rows.items():
            score = row[category]
            change = 100*(score['f1'] - ref[category]['f1'])
            lines.append(f"| {names[key]} | {score['tp']} | {score['fp']} | {score['fn']} | "
                         f"{score['precision']:.3%} | {score['recall']:.3%} | {score['f1']:.3%} | "
                         f"{change:+.3f} | {score['diameter_mae_px']:.3f} px | {score['union_dice']:.3%} |")
    lines.extend([
        '', 'Predictions and labels are paired one-to-one at mask IoU ≥ 0.50. Diameter MAE averages '
        'absolute errors on matched bubbles only. Different matched sets can change this value. '
        'Union Dice includes the bubble outlines and plume mask. The ROV reference is the union of '
        'annotated instances and does not independently label dense plumes.',
        '', '## Synthetic tracking consistency', '',
        'ID changes count adjacent frames in which the same visible target was matched to two different tracks. '
        'Missed targets can break a track without an adjacent ID change.', '',
        '| Mode | Produced tracks | Adjacent matches | ID changes |',
        '|---|---:|---:|---:|',
    ])
    for key, row in rows.items():
        s = row['synthetic']
        lines.append(f"| {names[key]} | {s['tracks']} | {s['consecutive_matches']} | {s['track_changes']} |")
    lines.extend(['', '## Engine preparation', '',
                  '| Mode | U-Net | YOLO bubble | YOLO person | Build total | Warm reload | YOLO fallback frames |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for key, row in rows.items():
        b = row['build_s']
        if b:
            fallback = sum(c['fallback'] for c in row['execution'].values())
            reload_time = f"{row['reload_s']:.3f} s" if 'reload_s' in row else 'n/a'
            lines.append(f"| {names[key]} | {b['unet']:.2f} s | {b['bubble']:.2f} s | {b['person']:.2f} s | "
                         f"{sum(b.values()):.2f} s | {reload_time} | {fallback} |")
    lines.extend(['', 'Compilation is a separate build step. Warm reload uses serialized plan bytes '
                  'with CUDA already initialized. The YOLO plans target 16∶9 video. When letterboxing '
                  'produces a different input shape, the corresponding branch runs in PyTorch.', ''])
    return '\n'.join(lines)


if __name__ == '__main__':
    import sys
    path = Path(sys.argv[1])
    path.with_suffix('.md').write_text(report(json.loads(path.read_bytes())), encoding='utf-8')
