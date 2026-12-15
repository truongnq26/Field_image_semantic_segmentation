"""Remove only explicitly empty polygons; back up originals and verify masks."""
import argparse
import copy
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('/home/pc/mmseg_AI/research')
SOURCE = ROOT / 'data_2000'
LABELS = ['background', 'Target corridor', 'Target crop row', 'Non target field']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def empty(shape):
    return shape.get('shape_type', 'polygon') == 'polygon' and shape.get('points') == []

def raster(data):
    h, w = data['imageHeight'], data['imageWidth']
    mask = np.full((h, w), 255, dtype=np.uint8)
    for shape in data['shapes']:
        pts = np.asarray(shape.get('points', []), dtype=np.float64)
        if pts.size == 0 or (pts.ndim == 2 and pts.shape[1] == 2 and len(pts) < 3):
            continue
        assert shape.get('shape_type', 'polygon') == 'polygon'
        assert pts.ndim == 2 and pts.shape[1] == 2 and np.isfinite(pts).all()
        pts = np.rint(pts)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [pts.astype(np.int32)], LABELS.index(shape['label']))
    return mask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    files = sorted(p for p in SOURCE.rglob('*') if p.is_file())
    before = {str(p.relative_to(SOURCE)): sha(p) for p in files}
    pending = []
    for p in files:
        if p.suffix.lower() != '.json':
            continue
        data = json.loads(p.read_text(encoding='utf-8-sig'))
        removed = [{'old_shape_index': i, 'label': s['label'], 'points': s['points']}
                   for i, s in enumerate(data['shapes']) if empty(s)]
        if not removed:
            continue
        updated = copy.deepcopy(data)
        updated['shapes'] = [s for s in updated['shapes'] if not empty(s)]
        assert updated['shapes'], f'Refuse empty annotation: {p}'
        assert np.array_equal(raster(data), raster(updated)), p
        pending.append((p, data, updated, removed))
    print(json.dumps({'files': len(pending), 'removed_polygons': sum(len(x[3]) for x in pending)}, indent=2))
    if not args.apply or not pending:
        return
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = ROOT / 'backups' / f'data2000_empty_polygons_{stamp}'
    out = ROOT / 'results' / f'data2000_empty_polygons_{stamp}'
    backup.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path('/home/pc/mmseg_AI/data/data_row/manifest.json').read_text())
    splits = {s['stem']: c['split'] for c in manifest['clips'] for s in c['samples']}
    # Back up every target before the first source mutation.
    for p, _, _, _ in pending:
        rel = p.relative_to(SOURCE)
        dest = backup / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        assert sha(p) == before[str(rel)], f'Source changed: {p}'
        shutil.copy2(p, dest)
        assert sha(dest) == before[str(rel)]
    records = []
    for p, original, updated, removed in pending:
        rel = str(p.relative_to(SOURCE))
        assert sha(p) == before[rel], f'Source changed: {p}'
        p.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        actual = json.loads(p.read_text())
        assert actual == updated
        diff = int(np.count_nonzero(raster(original) != raster(actual)))
        assert diff == 0
        records.append(dict(file=rel, source=str(p), image=str(p.with_suffix('.jpg')),
                            backup=str(backup / rel), split=splits.get(p.stem),
                            removed=removed, shapes_before=len(original['shapes']),
                            shapes_after=len(actual['shapes']), changed_mask_pixels=diff,
                            sha256_before=before[rel], sha256_after=sha(p)))
    after_files = sorted(p for p in SOURCE.rglob('*') if p.is_file())
    after = {str(p.relative_to(SOURCE)): sha(p) for p in after_files}
    assert before.keys() == after.keys(), 'File inventory changed'
    changed = {k for k in before if before[k] != after[k]}
    assert changed == {r['file'] for r in records}, 'Unexpected file changes'
    remaining = []
    for p in after_files:
        if p.suffix.lower() == '.json':
            for i, s in enumerate(json.loads(p.read_text(encoding='utf-8-sig'))['shapes']):
                assert not empty(s)
                if len(s.get('points', [])) < 3:
                    remaining.append(dict(file=str(p), shape_index=i, label=s.get('label'), points=s.get('points')))
    report = dict(status='PASS', backup=str(backup), changed_files=len(records),
                  removed_polygons=sum(len(r['removed']) for r in records),
                  all_masks_unchanged=True, unchanged_files=len(before)-len(records),
                  remaining_lt3_points=remaining, records=records)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    lines = ['DANH SÁCH ĐÃ XÓA POLYGON 0 ĐIỂM', f'Thời điểm: {stamp}',
             'Chỉ xóa shape polygon có points: []. Không xóa ảnh hoặc file JSON.',
             'Chỉ số shape bên dưới là chỉ số trước khi xóa, bắt đầu từ 0.',
             'Các shape còn lại giữ nguyên nội dung và thứ tự; JSON được định dạng lại.',
             'Mask trước–sau giống hệt theo rasterizer hiện tại (0 pixel thay đổi).',
             'Điều này không xác nhận ảnh đã đủ nhãn: vùng thiếu thực sự vẫn cần xem ảnh để vẽ lại.',
             'Snapshot data_row, config và checkpoint không bị thay đổi.', f'Backup: {backup}', '']
    for i, r in enumerate(records, 1):
        lines += [f'{i}. {r["file"]}', f'   JSON: {r["source"]}', f'   Ảnh: {r["image"]}',
                  f'   Split data_row: {r["split"]}', f'   Đã xóa: {r["removed"]}',
                  f'   Số shape: {r["shapes_before"]} → {r["shapes_after"]}',
                  '   Pixel mask thay đổi: 0', f'   Bản gốc để khôi phục: {r["backup"]}', '']
    lines += ['POLYGON <3 ĐIỂM CÒN GIỮ NGUYÊN:', json.dumps(remaining, ensure_ascii=False, indent=2)]
    (out / 'DANH_SACH_DA_XOA.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'output': str(out), 'backup': str(backup),
                      'changed_files': len(records), 'remaining_lt3_points': remaining}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
