"""Prepare four targeted identity-review cases from existing local 2-FPS videos.

Requires Pillow, ffmpeg, and ffprobe. No CUDA, model inference, network media,
graph changes, automatic human labels, or claim-accuracy estimates. Original
pixels are cropped/resized with aspect ratio preserved; no generated imagery.
Vxx labels identify question-view tracks; Cxx labels identify cached tracks.
Different Cxx tracks can be the same real person. Labels are anonymous and do
not expose the geometry matcher's proposed correspondence on the images.
This is targeted diagnostic review, not a random human evaluation sample.
"""
import thg_paths as _thg

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_CASES = ['NExTQA_test_03703', 'NExTQA_test_01721',
                 'NExTQA_test_03369', 'NExTQA_test_03801']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path, expected_hash=None):
    data = path.read_bytes()
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f'Source changed since scope report: {path}')
    return json.loads(data.decode('utf-8'))


def font(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def panel(image, caption, width=640, height=560):
    tile = Image.new('RGB', (width, height+40), '#f3f5f8')
    fitted = ImageOps.contain(image.convert('RGB'), (width-16, height-16))
    tile.paste(fitted, ((width-fitted.width)//2, (height-fitted.height)//2))
    ImageDraw.Draw(tile).text((10, height+7), caption, fill='#172336', font=font(19))
    return tile


def sheet(tiles, columns, title, destination):
    if not tiles:
        return
    w, h = tiles[0].size
    image = Image.new('RGB', (columns*w, 55+((len(tiles)+columns-1)//columns)*h), 'white')
    ImageDraw.Draw(image).text((12, 12), title, fill='#172336', font=font(23))
    for i, tile in enumerate(tiles):
        image.paste(tile, ((i % columns)*w, 55+(i//columns)*h))
    image.save(destination, quality=95, subsampling=0)


def track_points(points):
    frames = {}
    for point in points:
        f = int(point['frame'])
        if f in frames:
            raise ValueError('Duplicate frame within a trajectory')
        b = point['bbox']
        if len(b) != 4 or b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError('Invalid bounding box')
        frames[f] = b
    return frames


def select_frames(points):
    indices = sorted(points)
    return list(dict.fromkeys([indices[0], indices[len(indices)//2], indices[-1]])) if indices else []


def get_frames(video, requested, meta):
    # Do not follow a video symlink into an unavailable NFS mount.
    if video.is_symlink() or str(video).startswith('/share/'):
        raise ValueError('Use a regular local video file, not /share or a video symlink')
    if not video.is_file():
        raise FileNotFoundError(f'Local video missing: {video}')
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'stream=width,height,avg_frame_rate,nb_frames',
                            '-of', 'json', str(video)], capture_output=True, text=True,
                           check=True, timeout=30)
    stream = json.loads(probe.stdout)['streams'][0]
    fps = float(Fraction(stream['avg_frame_rate']))
    if abs(fps-float(meta['fps'])) > 0.01:
        raise ValueError('Video FPS differs from grounding metadata; do not use original-resolution media')
    if (int(stream['width']), int(stream['height'])) != (int(meta['width']), int(meta['height'])):
        raise ValueError('Video dimensions differ from the saved bounding-box coordinates')
    if stream.get('nb_frames', 'N/A') != 'N/A' and int(stream['nb_frames']) != int(meta['total_frames']):
        raise ValueError('Video frame count differs from grounding metadata')
    if not requested or min(requested) < 0 or max(requested) >= int(meta['total_frames']):
        raise ValueError('Requested frames exceed stored video metadata')
    expression = '+'.join(f'eq(n\\,{n})' for n in requested)
    with tempfile.TemporaryDirectory(prefix='thg_review_frames_') as tmp:
        result = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error',
                                 '-nostdin', '-i', str(video), '-map', '0:v:0',
                                 '-vf', 'select='+expression, '-vsync', '0',
                                 '-frames:v', str(len(requested)),
                                 str(Path(tmp)/'%05d.png')],
                                capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError(result.stderr[-1500:])
        paths = sorted(Path(tmp).glob('*.png'))
        if len(paths) != len(requested):
            raise ValueError(f'Decoded {len(paths)} frames, expected {len(requested)}')
        frames = {}
        for index, path in zip(requested, paths):
            with Image.open(path) as im:
                frames[index] = im.convert('RGB').copy()
    return frames, fps


def prepare_case(sid, inventory, candidates, out, video_root):
    record = inventory[sid]
    graph = read_json(Path(record['graph_file']), record['graph_sha256'])
    full = read_json(Path(record['grounding_file']), record['grounding_sha256'])
    if graph.get('sample_id') != sid or str(graph['grounding_task_id']) != record['grounding_task_id']:
        raise ValueError('Sample/task mismatch')
    rows = [r for r in candidates if r['sample_id'] == sid]
    if not rows:
        raise ValueError('No review references found')
    video = Path(rows[0]['video_path'])
    if video_root:
        video = video_root/video.name
    nodes = sorted([n for n in graph['scene_graph']['nodes'] if n.get('node_type') == 'person'],
                   key=lambda n: str(n['node_id']))
    tracks = sorted(full.get('tracks', []), key=lambda t: str(t['track_name']))
    vp = [(f'V{i+1:02d}', n, track_points(n.get('trajectory', []))) for i, n in enumerate(nodes)]
    cp = [(f'C{i+1:02d}', t, track_points(t.get('objects', []))) for i, t in enumerate(tracks)]
    requested = sorted({f for _, _, pts in vp+cp for f in select_frames(pts)})
    frames, fps = get_frames(video, requested, full['video_meta'])
    case_dir = out/sid
    case_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for f in requested:
        original = frames[f]
        original.save(case_dir/f'frame_{f:05d}.png')
        annotated = original.copy()
        draw = ImageDraw.Draw(annotated)
        for label, _, points in vp:
            if f not in points:
                continue
            x1, y1, x2, y2 = points[f]
            draw.rectangle((x1, y1, x2, y2), outline='#1378e6', width=3)
            x, y = max(0, x1), max(0, y1-24)
            draw.rectangle((x, y, x+54, y+24), fill='#1378e6')
            draw.text((x+3, y+1), label, fill='white', font=font(18))
        tiles.append(panel(annotated, f'Frame {f} | {f/fps:.2f} s'))
    sheet(tiles, 2, sid+' | Question-view tracks (V labels)', out/f'{sid}_view.jpg')
    crop_tiles = []
    for label, _, points in cp:
        chosen = select_frames(points)
        for j in range(3):
            if j >= len(chosen):
                crop_tiles.append(panel(Image.new('RGB', (420, 260), 'white'),
                                        label+' | no additional saved frame', 420, 260))
                continue
            f = chosen[j]
            im = frames[f]
            x1, y1, x2, y2 = points[f]
            px, py = .12*(x2-x1), .08*(y2-y1)
            bounds = (max(0, int(x1-px)), max(0, int(y1-py)),
                      min(im.width, int(x2+px+1)), min(im.height, int(y2+py+1)))
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                raise ValueError('Bounding box lies outside local frame')
            crop_tiles.append(panel(im.crop(bounds), f'{label} | frame {f} | {f/fps:.2f} s', 420, 260))
    sheet(crop_tiles, 3, sid+' | Cached track crops (C labels; rows may duplicate a person)',
          out/f'{sid}_cache.jpg')
    mapping = dict(sample_id=sid, video_path=str(video), fps=fps,
                   view_labels={label: n['node_id'] for label, n, _ in vp},
                   cache_labels={label: t['track_name'] for label, t, _ in cp},
                   selected_frames=requested,
                   graph_sha256=record['graph_sha256'], grounding_sha256=record['grounding_sha256'])
    map_path = case_dir/'label_map.json'
    if map_path.exists() and read_json(map_path) != mapping:
        raise ValueError('Existing label map differs; choose a fresh output folder')
    map_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    guide = [sid, 'Targeted diagnostic review; image sampling does not prove absence.',
             'Match each description to visible people first. Then report V labels and C labels.',
             'Use uncertain if the selected frames are insufficient. Different C labels can be the same person.', '']
    for r in rows:
        descriptions = []
        for item in json.loads(r['semantic_claims_json']):
            claim = item['claim']
            if claim['claim_type'] == 'visible_attribute':
                text = claim['temporal_evidence'].get('free_description', '')
                if text and text not in descriptions:
                    descriptions.append(text)
        guide.extend([r['reference_id']+': '+(' | '.join(descriptions) or
                      'See semantic_claims_json in participant_candidates.csv'),
                      'Human description match / V labels / C labels / notes: __________', ''])
    (case_dir/'questions.txt').write_text('\n'.join(guide)+'\n', encoding='utf-8')
    return rows, mapping


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path,
                   default=_thg.ROOT)
    p.add_argument('--case', action='append', help='Repeat for multiple sample IDs')
    p.add_argument('--video-root', type=Path, help='Optional directory of matching local 2-FPS videos')
    p.add_argument('--output-root', type=Path)
    args = p.parse_args()
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise SystemExit('ffmpeg and ffprobe must be available')
    base = args.project_root/'outputs/nextqa'
    inventory = {r['sample_id']: r for r in read_csv(base/'reference_scope_check_v1/view_scope_comparison.csv')}
    candidates = read_csv(base/'cross_id_track_check_v1/participant_candidates.csv')
    cases = list(dict.fromkeys(args.case or DEFAULT_CASES))
    out = args.output_root or base/'human_cross_id_review_v1'
    out.mkdir(parents=True, exist_ok=True)
    review_rows, failures = [], []
    for sid in cases:
        print('START:', sid, flush=True)
        try:
            rows, mapping = prepare_case(sid, inventory, candidates, out, args.video_root)
            review_rows.extend(dict(sample_id=sid, reference_id=r['reference_id'],
                                    semantic_claims_json=r['semantic_claims_json'],
                                    human_description_match='', human_view_labels='',
                                    human_cache_labels='', human_decision='', human_notes='') for r in rows)
            print('SAVED:', out/f'{sid}_view.jpg', flush=True)
            print('SAVED:', out/f'{sid}_cache.jpg', flush=True)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            failures.append(dict(sample_id=sid, reason=str(exc)))
            print('NOT PREPARED:', sid, str(exc), flush=True)
    review_file = out/'human_review.csv'
    if review_rows and not review_file.exists():
        with review_file.open('x', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(review_rows[0]))
            writer.writeheader()
            writer.writerows(review_rows)
    elif review_file.exists():
        existing = read_csv(review_file)
        keys = {(r['sample_id'], r['reference_id']) for r in existing}
        additions = [r for r in review_rows if (r['sample_id'], r['reference_id']) not in keys]
        if additions:
            with review_file.open(encoding='utf-8-sig', newline='') as f:
                fields = next(csv.reader(f))
            if any(set(r) != set(fields) for r in additions):
                raise ValueError('Existing human-review CSV has an incompatible schema')
            with review_file.open('a', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writerows(additions)
        print('Existing human labels preserved; new blank review rows added:', len(additions), flush=True)
    summary = dict(requested_cases=cases, prepared_cases=sorted({r['sample_id'] for r in review_rows}),
                   failures=failures, output=str(out),
                   interpretation='Targeted case diagnosis only; no human accuracy estimate. '
                   'No source graph, QA output, or existing human labels changed.')
    (out/'preparation_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
