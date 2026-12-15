"""Freeze corrected annotations; retain prior group/split identities, drop removed pairs.

No reallocation based on validation or test performance. Refuses overwrite.
Replay requires the exact corrected source hashes in the versioned manifest.
"""
import argparse
import copy
import hashlib
import json
import math
import shutil
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
from remove_empty_data2000_polygons import raster
from build_locked_semantic_dataset import make_preview

R=Path('/home/pc/mmseg_AI/research')
E=R/'experiments/data_row_v2_20261124'
CLASSES=['background','Target corridor','Target crop row','Non target field']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=R/'data_2000')
    ap.add_argument('--previous-manifest',type=Path,default=E/'provenance/previous_manifest.json')
    ap.add_argument('--replay-manifest',type=Path)
    ap.add_argument('--output',type=Path,default=Path('/home/pc/mmseg_AI/data/data_row_v2'))
    ap.add_argument('--version',default='data_row_v2_20261124',help='Version ID stored in manifest')
    a=ap.parse_args();src=a.source.resolve();out=a.output.resolve()
    assert src!=out and src not in out.parents and out not in src.parents
    assert not out.exists(), f'Refuse overwrite: {out}'
    previous=json.loads((a.replay_manifest or a.previous_manifest).read_text())
    clips=copy.deepcopy(previous['clips']);removed=[];seen=set();changed=[]
    for c in clips:
        kept=[]
        for s in c['samples']:
            jp=src/c['folder']/Path(s['annotation']).name
            ip=jp.with_suffix('.jpg')
            if not jp.exists() and not ip.exists() and not a.replay_manifest:
                removed.append(dict(stem=s['stem'],split=c['split'],group=c['group']));continue
            assert jp.is_file() and ip.is_file(),f'Unpaired: {jp}'
            assert s['stem'] not in seen;seen.add(s['stem'])
            ih,jh=sha(ip),sha(jp)
            assert ih==s['image_sha256'],f'Unexpected image change: {ip}'
            if a.replay_manifest:assert jh==s['annotation_sha256'],f'Source changed: {jp}'
            elif jh!=s['annotation_sha256']:changed.append(str(jp))
            s.update(image=str(ip),annotation=str(jp),image_sha256=ih,annotation_sha256=jh)
            kept.append(s)
        c['samples']=kept;c['count']=len(kept)
    clips=[c for c in clips if c['count']]
    assert seen=={p.stem for p in src.rglob('*.json')}=={p.stem for p in src.rglob('*.jpg')}
    out.mkdir(parents=True)
    for split in ('train','val','test'):
        for d in ('images','masks','annotations_source','previews'):(out/d/split).mkdir(parents=True)
    (out/'splits').mkdir()
    counts=Counter();pixels={s:np.zeros(256,dtype=np.int64) for s in ('train','val','test')}
    hashes={}; rows=[]; subs=defaultdict(list);folders=defaultdict(Counter);dates=defaultdict(Counter)
    brightness=defaultdict(Counter);sizes=Counter();all_groups=set()
    for c in clips:
        split=c['split'];assert c['group'] not in all_groups;all_groups.add(c['group'])
        for idx,s in enumerate(c['samples']):
            ip,jp=Path(s['image']),Path(s['annotation']);data=json.loads(jp.read_text())
            assert all(len(x.get('points',[]))>=3 for x in data['shapes'])
            image=cv2.imread(str(ip));assert image is not None
            h,w=image.shape[:2];assert (h,w)==(data['imageHeight'],data['imageWidth'])
            mask=raster(data);assert np.isin(mask,[0,1,2,3,255]).all()
            ih=s['image_sha256'];assert ih not in hashes or hashes[ih]==split;hashes[ih]=split
            shutil.copy2(ip,out/'images'/split/ip.name)
            shutil.copy2(jp,out/'annotations_source'/split/jp.name)
            mp=out/'masks'/split/(s['stem']+'.png');assert cv2.imwrite(str(mp),mask)
            mh=sha(mp)
            if a.replay_manifest:assert mh==s['mask_sha256']
            s['mask_sha256']=mh
            assert sha(out/'images'/split/ip.name)==ih
            assert sha(out/'annotations_source'/split/jp.name)==s['annotation_sha256']
            bins=np.bincount(mask.ravel(),minlength=256);pixels[split]+=bins
            counts[split]+=1;subs[split].append(s['stem']);folders[c['folder']][split]+=1;dates[s['stem'][:8]][split]+=1
            if split=='test':subs['test_old' if c['historical'] else 'test_new'].append(s['stem'])
            gray=cv2.cvtColor(cv2.resize(image,(320,180)),cv2.COLOR_BGR2GRAY)
            mean=float(gray.mean());band='dark_<90' if mean<90 else 'normal_90_150' if mean<150 else 'bright_>=150'
            brightness[split][band]+=1;sizes[f'{w}x{h}']+=1
            rows.append(dict(stem=s['stem'],split=split,group=c['group'],folder=c['folder'],
                             date=s['stem'][:8],brightness_mean=mean,brightness_band=band,
                             pixel_counts=bins[:4].tolist(),ignore_pixels=int(bins[255]),
                             image_sha256=ih,annotation_sha256=s['annotation_sha256'],mask_sha256=mh))
            if idx==len(c['samples'])//2:make_preview(ip,mask,out/'previews'/split/(s['stem']+'.jpg'))
        print(c['group'],c['count'],split,flush=True)
    for name,stems in subs.items():(out/'splits'/f'{name}.txt').write_text(''.join(s+'\n' for s in sorted(stems)))
    for x,y in [('train','val'),('train','test'),('val','test')]:assert not set(subs[x])&set(subs[y])
    for c in clips:
        for s in c['samples']:
            assert sha(Path(s['annotation']))==s['annotation_sha256'],'Source modified during build'
            assert sha(Path(s['image']))==s['image_sha256'],'Image modified during build'
    freq=pixels['train'][:4]/pixels['train'][:4].sum();assert (freq>0).all()
    weights=1/np.sqrt(freq);weights/=weights.mean()
    stats=dict(total=len(rows),counts=dict(counts),groups=dict(Counter(c['split'] for c in clips)),
               classes=CLASSES,ignore_index=255,train_class_weights=weights.round(8).tolist(),
               splits={s:dict(images=counts[s],pixel_counts=pixels[s][:4].tolist(),ignore_pixels=int(pixels[s][255])) for s in counts},
               folders=dict(folders),dates=dict(dates),brightness=dict(brightness),dimensions=dict(sizes),
               removed_since_previous=removed,changed_annotations_vs_previous=changed,
               brightness_note='Mean grayscale at 320x180; descriptive proxy, not measured illumination lux.',
               crop_species_and_growth_stage='Not annotated per image; do not infer scientifically from date alone.')
    manifest=dict(version=a.version,source=str(src),output=str(out),
                  split_seed=previous.get('split_seed',20261123),
                  previous_manifest_sha256=sha(a.replay_manifest or a.previous_manifest),
                  policy='Keep previous clip and split IDs; remove absent pairs only; corrected labels frozen. No new random split.',
                  raster_policy='Round to nearest integer, clip image borders, fill in source shape order; last polygon wins; uncovered=255.',clips=clips)
    save(out/'manifest.json',manifest);save(out/'stats.json',stats);save(out/'samples.json',rows)
    (out/'BUILD_COMPLETE').write_text(sha(out/'manifest.json')+'\n')
    (out/'classes.txt').write_text('\n'.join(f'{i}: {c}' for i,c in enumerate(CLASSES))+'\n255: ignore\n')
    print(json.dumps(dict(status='PASS',counts=counts,groups=stats['groups'],weights=stats['train_class_weights'],removed=len(removed)),indent=2))

if __name__=='__main__':main()
