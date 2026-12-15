"""Independently check frozen masks, source-copy hashes, groups and prior membership."""
import json
import hashlib
from pathlib import Path
from collections import Counter
import argparse
import cv2
import numpy as np
from remove_empty_data2000_polygons import raster

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,default=Path('/home/pc/mmseg_AI/data/data_row_v2'))
    a=ap.parse_args();root=a.data_root;m=json.loads((root/'manifest.json').read_text());stats=json.loads((root/'stats.json').read_text())
    assert (root/'BUILD_COMPLETE').read_text().strip()==sha(root/'manifest.json')
    prev=json.loads(Path('/home/pc/mmseg_AI/research/experiments/data_row_v2_20261124/provenance/previous_manifest.json').read_text())
    lookup={s['stem']:(c['split'],c['group']) for c in prev['clips'] for s in c['samples']}
    counts=Counter();seen=set();groups=set();pixels={s:np.zeros(256,dtype=np.int64) for s in ['train','val','test']};content={}
    membership={s:set() for s in pixels}
    for c in m['clips']:
        assert c['group'] not in groups;groups.add(c['group']);assert c['count']==len(c['samples'])
        for s in c['samples']:
            stem=s['stem'];split=c['split'];assert stem not in seen;seen.add(stem)
            assert lookup[stem]==(split,c['group']);membership[split].add(stem)
            ip=root/'images'/split/(stem+'.jpg');jp=root/'annotations_source'/split/(stem+'.json');mp=root/'masks'/split/(stem+'.png')
            for p,k in [(ip,'image_sha256'),(jp,'annotation_sha256'),(mp,'mask_sha256')]:assert sha(p)==s[k]
            assert content.get(s['image_sha256'],split)==split;content[s['image_sha256']]=split
            im=cv2.imread(str(ip));mask=cv2.imread(str(mp),cv2.IMREAD_UNCHANGED)
            assert mask.dtype==np.uint8 and mask.ndim==2 and mask.shape==im.shape[:2]
            assert np.isin(mask,[0,1,2,3,255]).all()
            assert np.array_equal(mask,raster(json.loads(jp.read_text()))),'Raster differs from frozen JSON'
            pixels[split]+=np.bincount(mask.ravel(),minlength=256);counts[split]+=1
    for split in membership:
        assert set((root/'splits'/f'{split}.txt').read_text().splitlines())==membership[split]
        assert set(p.stem for p in (root/'images'/split).glob('*.jpg'))==membership[split]
        assert set(p.stem for p in (root/'masks'/split).glob('*.png'))==membership[split]
        assert counts[split]==stats['counts'][split]
        assert pixels[split][:4].tolist()==stats['splits'][split]['pixel_counts']
        assert int(pixels[split][255])==stats['splits'][split]['ignore_pixels']
    a=set((root/'splits/test_old.txt').read_text().splitlines());b=set((root/'splits/test_new.txt').read_text().splitlines())
    assert not a&b and a|b==membership['test']
    result=dict(status='PASS',images=len(seen),groups=len(groups),counts=counts,test_old=len(a),test_new=len(b),
                mask_ids=[0,1,2,3,255],checks='Hashes, rerasterize, image/mask dimensions, class IDs, exact duplicates, group/split retention, pixel statistics.',
                limitations='Not near-duplicate/physical-row independence or complete semantic audit.')
    (root/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
