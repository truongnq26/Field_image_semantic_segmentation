#!/usr/bin/env python3
"""Read-only LabelMe audit. Outputs are always outside the source dataset."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.validation import explain_validity

CLASSES = ['background', 'Target corridor', 'Target crop row', 'Non target field']
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    if out == root or root in out.parents:
        raise ValueError('Output must be outside source')
    out.mkdir(parents=True, exist_ok=False)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    images = [p for p in files if p.suffix.lower() in EXT]
    annotations = [p for p in files if p.suffix.lower() == '.json']
    image_by_stem = defaultdict(list)
    json_by_stem = defaultdict(list)
    for p in images:
        image_by_stem[str(p.with_suffix(''))].append(p)
    for p in annotations:
        json_by_stem[str(p.with_suffix(''))].append(p)
    issues, records = [], []
    hashes, names, labelcounts = defaultdict(list), defaultdict(list), Counter()
    folders = defaultdict(Counter)

    def issue(path, code, severity='review', **detail):
        issues.append(dict(file=str(path.relative_to(root)), code=code, severity=severity, **detail))

    for jp in annotations:
        folders[jp.parent.name]['json'] += 1
        if not image_by_stem[str(jp.with_suffix(''))]:
            issue(jp, 'orphan_json', 'error')
    for idx, ip in enumerate(images):
        rel = str(ip.relative_to(root))
        folders[ip.parent.name]['images'] += 1
        names[ip.name].append(rel)
        hashes[hashlib.sha256(ip.read_bytes()).hexdigest()].append(rel)
        if len(image_by_stem[str(ip.with_suffix(''))]) > 1:
            issue(ip, 'ambiguous_image_stem', 'error')
        try:
            with Image.open(ip) as p:
                p.verify()
            with Image.open(ip) as p:
                p.load()
                if p.getexif().get(274, 1) != 1:
                    issue(ip, 'exif_orientation', value=p.getexif().get(274))
        except Exception as e:
            issue(ip, 'image_decode', 'error', message=str(e))
        im = cv2.imread(str(ip))
        if im is None:
            issue(ip, 'opencv_decode', 'error')
            continue
        h, w = im.shape[:2]
        jps = json_by_stem[str(ip.with_suffix(''))]
        if len(jps) != 1:
            issue(ip, 'missing_or_ambiguous_json', 'error', count=len(jps))
            continue
        jp = jps[0]
        try:
            data = json.loads(jp.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict) or not isinstance(data.get('shapes'), list):
                raise ValueError('Expected object containing shapes list')
        except Exception as e:
            issue(jp, 'json_parse_or_schema', 'error', message=str(e))
            continue
        folders[ip.parent.name]['pairs'] += 1
        if (data.get('imageWidth'), data.get('imageHeight')) != (w, h):
            issue(jp, 'dimension_mismatch', 'error', image=[w, h], annotation=[data.get('imageWidth'), data.get('imageHeight')])
        imagepath = str(data.get('imagePath', ''))
        if PureWindowsPath(imagepath).name != ip.name:
            issue(jp, 'imagePath_mismatch', 'error', imagePath=imagepath, actual=ip.name)
        if data.get('imageData'):
            issue(jp, 'embedded_imageData_present', message='Check embedded image agrees with external JPEG before editing')
        if not data['shapes']:
            issue(jp, 'empty_annotation', 'error')
        mask = np.full((h, w), 255, np.uint8)
        layers = np.zeros((4, h, w), np.uint8)
        seen, shape_counts, valid_counts, geometries = set(), Counter(), Counter(), []
        for si, s in enumerate(data['shapes']):
            if not isinstance(s, dict):
                issue(jp, 'shape_schema', 'error', shape=si)
                continue
            label = s.get('label')
            labelcounts[str(label)] += 1
            shape_counts[str(label)] += 1
            detail = dict(shape=si, label=label)
            if label not in CLASSES:
                issue(jp, 'unknown_label', 'error', **detail)
                continue
            if s.get('shape_type', 'polygon') != 'polygon':
                issue(jp, 'non_polygon', 'error', shape_type=s.get('shape_type'), **detail)
                continue
            try:
                pts = np.asarray(s.get('points', []), dtype=float)
                if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                    raise ValueError(f'Invalid points shape {pts.shape}')
                if not np.isfinite(pts).all():
                    raise ValueError('NaN/Inf coordinate')
            except Exception as e:
                issue(jp, 'invalid_points', 'error', message=str(e), **detail)
                continue
            if len(np.unique(pts, axis=0)) < 3:
                issue(jp, 'fewer_than_3_distinct_points', 'error', **detail)
                continue
            poly = Polygon(pts)
            if not poly.is_valid:
                issue(jp, 'invalid_polygon_geometry', 'error', reason=explain_validity(poly), **detail)
            if poly.area < 1:
                issue(jp, 'zero_or_subpixel_area', 'error', area=float(poly.area), **detail)
            elif poly.area < 16:
                issue(jp, 'tiny_polygon', area=float(poly.area), **detail)
            excess = float(max(0, -pts[:, 0].min(), -pts[:, 1].min(), pts[:, 0].max()-(w-1), pts[:, 1].max()-(h-1)))
            if excess > 0:
                issue(jp, 'out_of_bounds_gt2px' if excess > 2 else 'edge_coordinate_le2px',
                      'error' if excess > 2 else 'info', max_excess_pixels=excess, **detail)
            # Direction/order-invariant comparison of an otherwise identical polygon.
            key = (label, poly.normalize().wkb_hex)
            if key in seen:
                issue(jp, 'duplicate_polygon', **detail)
            seen.add(key)
            if poly.is_valid:
                geometries.append((si, label, poly))
            pix = np.rint(pts)
            pix[:, 0] = np.clip(pix[:, 0], 0, w-1)
            pix[:, 1] = np.clip(pix[:, 1], 0, h-1)
            pix = pix.astype(np.int32)
            cid = CLASSES.index(label)
            cv2.fillPoly(mask, [pix], cid)
            cv2.fillPoly(layers[cid], [pix], 1)
            valid_counts[label] += 1
        overlaps = []
        for a, (si, la, ga) in enumerate(geometries):
            for sj, lb, gb in geometries[a+1:]:
                if la != lb:
                    area = ga.intersection(gb).area
                    if area > 4:
                        overlaps.append(dict(shapes=[si, sj], labels=[la, lb], area_pixels=float(area)))
        total_overlap_area = sum(x['area_pixels'] for x in overlaps)
        if total_overlap_area > max(100, h*w*.001):
            issue(jp, 'substantial_cross_class_overlap', area_fraction_pairwise=total_overlap_area/(h*w), pairs=overlaps)
        counts = np.bincount(mask.ravel(), minlength=256)
        ignored = int(counts[255])
        if ignored/(h*w) > .005:
            issue(jp, 'unlabelled_gt0_5percent', ignore_pixels=ignored, fraction=ignored/(h*w))
        for label in valid_counts:
            if counts[CLASSES.index(label)] == 0:
                issue(jp, 'class_fully_overwritten', label=label)
        if not valid_counts['Target corridor'] and not valid_counts['Target crop row']:
            issue(jp, 'no_target_classes', 'info')
        elif not valid_counts['Target corridor'] or not valid_counts['Target crop row']:
            issue(jp, 'only_one_target_class', labels_present=list(valid_counts))
        records.append(dict(image=rel, annotation=str(jp.relative_to(root)), width=w, height=h,
                            checked=data.get('checked'), shape_counts=dict(shape_counts),
                            raster_pixel_counts={**{c:int(counts[i]) for i,c in enumerate(CLASSES)}, 'ignore':ignored},
                            cross_class_overlap_area_pairwise=total_overlap_area))
        if (idx+1)%200 == 0:
            print(f'{idx+1}/{len(images)} audited', flush=True)
    duplicate_images = [v for v in hashes.values() if len(v)>1]
    duplicate_names = [v for v in names.values() if len(v)>1]
    summary = dict(root=str(root), image_count=len(images), json_count=len(annotations), paired_count=len(records),
                   folders={k:dict(v) for k,v in folders.items()}, labels=dict(labelcounts),
                   issue_counts=dict(Counter(x['code'] for x in issues)),
                   severity_files={s:len({x['file'] for x in issues if x['severity']==s}) for s in ['error','review','info']},
                   duplicate_image_groups=duplicate_images, duplicate_filename_groups=duplicate_names,
                   other_extensions=dict(Counter(p.suffix for p in files if p.suffix.lower() not in EXT|{'.json'})),
                   thresholds={'unlabelled_fraction':.005,'overlap_area_fraction_pairwise':.001,'oob_pixels':2},
                   caveat='Review flags are not automatically errors; absent classes, overlap and ignore can be intentional. No source modified.')
    for name, obj in [('summary.json',summary), ('issues.json',issues), ('per_image.json',records)]:
        (out/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
