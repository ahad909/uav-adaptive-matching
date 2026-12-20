"""Run the noise recovery example from development pair 41, without labels."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from main import read_rgb, run

INPUT = Path('demo_inputs')
OUTPUT = Path('demo_output')


def write_rgb(path, image):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")


def prepare():
    from experiments.conditions import Case, perturb
    from src.dataset_loader import discover_pairs, load_images

    item = next(f for f in discover_pairs() if f.number == 41)
    a, b = load_images(item)
    write_rgb(INPUT/'sensed.png', perturb(a, 41, Case('noise', 5)))
    write_rgb(INPUT/'reference.png', b)


def overlay(frame, reference, matrix):
    size = reference.shape[1], reference.shape[0]
    warped = cv2.warpPerspective(frame, matrix, size)
    mask = cv2.warpPerspective(np.ones(frame.shape[:2], np.uint8), matrix, size,
                               flags=cv2.INTER_NEAREST).astype(bool)
    left = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    right = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    colored = np.dstack([left, right, right])
    colored[~mask] = np.repeat(right[~mask, None], 3, axis=1)
    return colored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Extract pair 41 from SUIRD v1.0')
    if parser.parse_args().prepare:
        prepare()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    a, b = [read_rgb(INPUT/name) for name in ('sensed.png','reference.png')]
    result, decision = run(a, b)
    OUTPUT.mkdir(exist_ok=True)
    report = json.dumps(decision, indent=2, allow_nan=False)
    (OUTPUT/'decision.json').write_text(report+'\n')
    print(report)
    if result is None:
        raise SystemExit('Registration rejected')
    write_rgb(OUTPUT/'registered.png',cv2.warpPerspective(a,result.homography,b.shape[1::-1]))
    before = overlay(a,b,np.eye(3))
    after = overlay(a,b,result.homography)
    write_rgb(OUTPUT/'before.png',before)
    write_rgb(OUTPUT/'after.png',after)
    matches = np.hstack((a,b))
    selected = np.flatnonzero(result.inliers)
    for index in selected[::max(1,len(selected)//16)][:16]:
        x = tuple(np.rint(result.source[index]).astype(int))
        y = tuple(np.rint(result.target[index]+[a.shape[1],0]).astype(int))
        cv2.line(matches,x,y,(0,32,38),3,cv2.LINE_AA)
        cv2.line(matches,x,y,(255,224,68),1,cv2.LINE_AA)
        for pt in (x,y):
            cv2.circle(matches,pt,5,(9,32,52),-1,cv2.LINE_AA)
            cv2.circle(matches,pt,3,(255,224,68),-1,cv2.LINE_AA)
    write_rgb(OUTPUT/'matches.jpg',matches)
    write_rgb(OUTPUT/'registration.jpg',np.vstack((matches,np.hstack((before,after)))))


if __name__ == '__main__':
    main()
