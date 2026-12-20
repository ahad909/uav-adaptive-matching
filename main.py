"""Combined GF-AFM command-line interface. Supply the sensed frame first."""
from argparse import ArgumentParser
from pathlib import Path
import json

import cv2

from src.fusion import Config, register

CONFIG = Path(__file__).parent / 'configs/combined.json'


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Cannot decode image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run(first, second, exhaustive=False):
    cfg = Config(**json.loads(CONFIG.read_text()))
    result, decision = register(first, second, cfg, exhaustive)
    decision['sensed_to_reference'] = result.homography.tolist() if result else None
    return result, decision


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('sensed')
    parser.add_argument('reference')
    parser.add_argument('--exhaustive', action='store_true')
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    try:
        a, b = read_rgb(args.sensed), read_rgb(args.reference)
        if min(*a.shape[:2], *b.shape[:2]) < 2:
            raise ValueError('Images need at least two rows and columns')
        result, decision = run(a, b, args.exhaustive)
    except (ValueError, cv2.error) as error:
        parser.error(str(error))
    decision['attempt_count'] = decision['attempts']
    decision['attempts'] = decision.pop('trace')
    print(json.dumps(decision, indent=2, allow_nan=False))
    return 0 if result else 1


if __name__ == '__main__':
    raise SystemExit(main())
