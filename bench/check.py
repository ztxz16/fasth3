"""Compare saved FastLLM and FastH3 benchmark runs, without a GPU or model."""
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median


def read_run(folder):
    rows = {}
    for line in (folder / 'results.jsonl').read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        key = row['key']
        if key in rows or not (0 < row['seconds'] < 7200):
            raise ValueError(f'{folder}: invalid or duplicate row {key}')
        rows[key] = row
    return rows


def compare(baseline, candidate):
    before, after = read_run(baseline), read_run(candidate)
    if before.keys() != after.keys() or 'text-0' not in before:
        raise ValueError('Different case sets or missing first request')
    warm = [k for k in before if k.startswith('text-') and k != 'text-0']
    if not warm:
        raise ValueError('Missing warm samples')

    print('Case         FastLLM(s)   FastH3(s)   MP4   Video   Audio')
    exact = True
    for key, a in before.items():
        b = after[key]
        for item in ['seed', 'width', 'height', 'frames', 'mode', 'duration', 'audio_seconds']:
            if a[item] != b[item]:
                raise ValueError(f'{key}: mismatched {item}')
        flags = [a[k] == b[k] for k in ['sha256', 'video_sha256', 'audio_sha256']]
        exact &= all(flags)
        matches = '    '.join('yes' if v else ' NO' for v in flags)
        print(f"{key:<12} {a['seconds']:>9.4f}  {b['seconds']:>10.4f}   {matches}")
    old, new = [median(run[k]['seconds'] for k in warm) for run in (before, after)]
    print(f'Warm text median over {len(warm)} clips: {old:.4f}s -> {new:.4f}s '
          f'(latency {100*(new/old - 1):+.2f}%)')
    if not exact:
        raise SystemExit('Not bit-identical. Check the MP4, decoded video and PCM columns separately.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    compare(**vars(parser.parse_args()))
