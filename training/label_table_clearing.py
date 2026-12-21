"""Generate visible semantic masks and pixel-space boxes for the table-clearing head camera.

Run from the robot PC: .venv/bin/python label_table_clearing.py
A snapshot covers all committed episodes at startup; rerunning appends newly saved episodes.
"""
import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from table_clearing_masks import plate_and_cup_masks
from table_trash_masks import trash_mask


CATEGORIES = ('plate', 'cup', 'trash')
HEAD = 'videos/observation.images.head/'
COLORS = ((50, 220, 60), (220, 120, 40), (20, 70, 230))
PNG_PARAMS = [cv2.IMWRITE_PNG_BILEVEL, 1]
DEFAULT = Path('data/table_clearing_30fps')


def snapshot(source):
    info = json.loads((source/'meta/info.json').read_text())
    meta = pd.concat(pd.read_parquet(f) for f in (source/'meta/episodes').rglob('*.parquet'))
    episodes = []
    for row in meta.sort_values('episode_index').to_dict('records'):
        ep = int(row['episode_index'])
        if ep >= info['total_episodes']:
            continue
        episodes.append(dict(episode_index=ep, index=int(row['dataset_from_index']),
                             length=int(row['length']), video_frame=round(row[HEAD+'from_timestamp']*info['fps']),
                             video=f"{HEAD}chunk-{int(row[HEAD+'chunk_index']):03}/file-{int(row[HEAD+'file_index']):03}.mp4"))
    if [e['episode_index'] for e in episodes] != list(range(info['total_episodes'])) or sum(e['length'] for e in episodes) != info['total_frames']:
        raise ValueError('Inconsistent source metadata. Check that the writer has finished saving.')
    return dict(source=str(source.resolve()), fps=info['fps'], episodes=episodes)


def annotation(mask, category, rel, root):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [list(cv2.boundingRect(c)) for c in contours if cv2.contourArea(c)>=30]
    area = cv2.countNonZero(mask)
    if not cv2.imwrite(str(root/rel), mask, PNG_PARAMS):
        raise IOError(root/rel)
    return dict(category=category, mask=rel.as_posix(), area=area, bbox_xywh=list(cv2.boundingRect(mask)) if area else None,
                boxes_xywh=boxes)


def build_episode(args):
    source, root, e = args
    cv2.setNumThreads(1)
    ep = e['episode_index']
    name = f'episode_{ep:03}'
    cap = cv2.VideoCapture(str(source/e['video']), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, e['video_frame']):
        raise IOError(e['video'])
    subdirs = [Path('masks')/category/name for category in CATEGORIES]
    for sub in subdirs:
        (root/sub).mkdir(parents=True, exist_ok=True)
    manifest = root/'episodes'/f'{name}.jsonl'
    manifest_tmp = manifest.with_suffix('.tmp')
    thumbs = []
    with manifest_tmp.open('w') as f:
        for i in range(e['length']):
            ok, im = cap.read()
            if not ok or im.shape[:2]!=(480,640):
                raise IOError((e['video'], ep, i))
            plate, cup = plate_and_cup_masks(im)
            trash = trash_mask(im, plate_mask=plate, cup_mask=cup)
            masks = (plate,cup,trash)
            labels = [annotation(m,cat,sub/f'{i:06}.png',root) for m,cat,sub in zip(masks,CATEGORIES,subdirs)]
            f.write(json.dumps(dict(episode_index=ep, frame_index=i, index=e['index']+i, video=e['video'],
                                    video_frame=e['video_frame']+i, objects=labels),separators=(',',':'))+'\n')
            if i in {0,e['length']//4,e['length']//2,3*e['length']//4,e['length']-1}:
                for lab,m,color in zip(labels,masks,COLORS):
                    im[m>0]=im[m>0]*.55+np.array(color)*.45
                    for x,y,w,h in lab['boxes_xywh']:
                        cv2.rectangle(im,(x,y),(x+w-1,y+h-1),color,2)
                thumbs.append(cv2.resize(im,(192,144)))
    cap.release()
    if not cv2.imwrite(str(root/'episodes'/f'{name}.jpg'),np.hstack(thumbs)):
        raise IOError('Preview write failed')
    manifest_tmp.replace(manifest)
    return ep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path,default=DEFAULT)
    p.add_argument('--workers', type=int,default=6)
    args=p.parse_args()
    src = args.source.resolve()
    target = src.with_name(src.name + '_labels')
    with (target.parent / ('.' + target.name + '.lock')).open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(1, 'Another labeling process is already running for this dataset.\n')
        publish(src, target, args.workers)


def publish(src, target, workers):
    snap = snapshot(src)
    if target.exists():
        previous=json.loads((target/'source_snapshot.json').read_text())['episodes']
        if previous != snap['episodes'][:len(previous)]:
            raise ValueError('Existing episode mapping changed. Review existing labels before regeneration.')
        root=target
    else:
        root=target.with_name(target.name+'.partial');previous=[]
    root.mkdir(exist_ok=True);(root/'episodes').mkdir(exist_ok=True)
    completed=list(snap['episodes'][:len(previous)])
    if any(not (root/'episodes'/f"episode_{e['episode_index']:03}.jsonl").exists() for e in completed):
        raise ValueError('Missing existing episode manifest')
    jobs=[(src,root,e) for e in snap['episodes'][len(previous):]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ep in pool.map(build_episode,jobs):
            print(f'Finished episode {ep}', flush=True)
    overview=[]; seen=0; empty={c:0 for c in CATEGORIES}
    with (root/'frames.tmp').open('wb') as out:
        for e in snap['episodes']:
            name=f"episode_{e['episode_index']:03}"
            with (root/'episodes'/f'{name}.jsonl').open('rb') as f:
                for idx,line in enumerate(f):
                    row=json.loads(line)
                    assert row['index']==seen==e['index']+idx and row['frame_index']==idx and row['video_frame']==e['video_frame']+idx
                    for obj in row['objects']:
                        empty[obj['category']]+=obj['area']==0
                    out.write(line);seen+=1
            overview.append(cv2.imread(str(root/'episodes'/f'{name}.jpg')))
    assert seen==sum(e['length'] for e in snap['episodes'])
    (root/'frames.tmp').replace(root/'frames.jsonl')
    cv2.imwrite(str(root/'preview.jpg'),np.vstack(overview))
    summary=dict(source=str(src), fps=snap['fps'], episodes=len(snap['episodes']), frames=seen,
                 classes=list(CATEGORIES), empty_masks=empty, mask_values=[0,255], frame_size=[640,480],
                 bbox_format='pixel x,y,width,height; bbox_xywh encloses the class union; boxes_xywh are visible connected components, not persistent object IDs.',
                 method='Auto-labels using dishware and waste color/appearance on fixed blue worktop. Film, fully or partly obscured items, wire reflections and touching instances have uncertain boundaries.')
    for name,value in [('source_snapshot.json',snap),('summary.json',summary)]:
        tmp=root/(name+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(root/name)
    if root!=target:
        root.rename(target)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
