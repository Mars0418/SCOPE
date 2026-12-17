"""Read a few original ZIP members; make traceable exocentric headwear contact sheets."""
import collections
import importlib.util
import io
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT = ROOT / 'outputs/egobody_scene_eyewear_20261025'
SOURCE = ROOT / 'outputs/egobody_gaze400_v1'

def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('egobody_archive_reader', ROOT / 'src/scripts/egobody_full_gt_20261021.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.ArchiveReader()
    cameras = json.loads((SOURCE / 'cameras.json').read_text())
    grouped = collections.defaultdict(list)
    for line in (SOURCE / 'inputs.jsonl').open():
        r = json.loads(line)
        grouped[r['scene']].append(r)
    def rank(r):
        widths = []
        eye = np.asarray(r['eye_annotation_master_m'])
        for cam in r['rgb_entries']:
            c = cameras[r['recording']][cam]
            rt, k = np.asarray(c['RT']), np.asarray(c['K'])
            p = rt[:, :3] @ eye + rt[:, 3]
            uv = k @ p
            if p[2] > .6:
                uv = uv[:2] / uv[2]
                if 180 < uv[0] < 1740 and 140 < uv[1] < 940:
                    widths.append(float(k[0, 0] * .3 / p[2]))
        return sorted(widths, reverse=True)[1] if len(widths) >= 2 else 0
    fontpath = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    def font(n):
        return ImageFont.truetype(fontpath, n) if Path(fontpath).exists() else ImageFont.load_default()
    ftitle, fbody, fsmall = font(23), font(17), font(13)
    records = []
    crop_rows = []
    overrides = json.loads((OUT / 'selection_overrides.json').read_text()) if (OUT / 'selection_overrides.json').exists() else {}
    for scene, values in sorted(grouped.items()):
        # Evaluate deterministic evenly spaced candidates, no target/gaze direction.
        indices = np.unique(np.linspace(0, len(values) - 1, min(250, len(values))).astype(int))
        row = max((values[int(i)] for i in indices), key=rank)
        if scene in overrides:
            row = next(v for v in values if v['sample_id'] == overrides[scene])
        directory = OUT / scene
        directory.mkdir(exist_ok=True)
        names = list(row['rgb_entries'])
        canvas = Image.new('RGB', (360 * len(names), 660), '#f3f5f7')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), scene, font=ftitle, fill='#122334')
        draw.text((12, 39), f"{row['recording']} | frame {row['frame']} | original RGB + enlarged head crop", font=fsmall, fill='#334455')
        views, crops = [], []
        for i, cam in enumerate(names):
            data = reader.read('kinect_color.zip', row['rgb_entries'][cam])
            (directory / f'{cam}_original.jpg').write_bytes(data)
            im = Image.open(io.BytesIO(data)).convert('RGB')
            c = cameras[row['recording']][cam]
            rt, k, dist = np.asarray(c['RT']), np.asarray(c['K']), np.asarray(c['distortion'])
            eye = np.asarray(row['eye_annotation_master_m'])
            p = rt[:, :3] @ eye + rt[:, 3]
            uv, _ = cv2.projectPoints(p.reshape(1, 3), np.zeros(3), np.zeros(3), k, dist)
            x, y = uv.reshape(2)
            width = float(k[0, 0] * .56 / p[2])
            # Include the visor, forehead band and upper shoulders. This is a visual
            # inspection crop, not the narrower head box used during training.
            box = [int(round(x - width * .5)), int(round(y - width * .48)),
                   int(round(x + width * .5)), int(round(y + width * .52))]
            box[0] = max(0, min(im.width - 1, box[0])); box[2] = max(box[0]+1, min(im.width, box[2]))
            box[1] = max(0, min(im.height - 1, box[1])); box[3] = max(box[1]+1, min(im.height, box[3]))
            crop = im.crop(box)
            crop.save(directory / f'{cam}_head.jpg', quality=95)
            context = im.resize((360, 203), Image.Resampling.LANCZOS)
            ctx = ImageDraw.Draw(context)
            ctx.rectangle([box[0]*360/im.width, box[1]*203/im.height,
                           box[2]*360/im.width, box[3]*203/im.height], outline='#ffda36', width=2)
            xx = i * 360
            draw.text((xx+10, 67), cam, font=fbody, fill='#122334')
            canvas.paste(context, (xx, 94))
            canvas.paste(crop.resize((350, 350), Image.Resampling.LANCZOS), (xx+5, 304))
            draw.rectangle((xx+8, 624, xx+350, 650), fill='#f3f5f7')
            draw.text((xx+12, 629), f'Native crop: {crop.width} x {crop.height} px', font=fsmall, fill='#334455')
            crops.append((cam, crop))
            views.append(dict(camera=cam, original_member=row['rgb_entries'][cam][-1],
                              raw_eye_pixel=uv.reshape(2).tolist(), crop_box_raw_pixels=box,
                              original=f'{scene}/{cam}_original.jpg', crop=f'{scene}/{cam}_head.jpg'))
        canvas.save(OUT / f'{scene}.jpg', quality=93)
        records.append(dict(scene=scene, room=row['room'], sample_id=row['sample_id'], recording=row['recording'],
                            frame=row['frame'], views=views, contact_sheet=f'{scene}.jpg'))
        crop_rows.append((scene, crops))
        print('EXPORTED', scene, row['sample_id'], len(names), flush=True)
    reader.close()
    for page in range(3):
        contact = Image.new('RGB', (1000, 1100), 'white')
        draw = ImageDraw.Draw(contact)
        for j, (scene, crops) in enumerate(crop_rows[page*5:(page+1)*5]):
            draw.text((6, j*220+2), scene, font=fbody, fill='black')
            for i, (cam, crop) in enumerate(crops):
                contact.paste(crop.resize((195, 185), Image.Resampling.LANCZOS), (i*200, j*220+30))
                draw.text((i*200+4, j*220+30), cam, font=fsmall, fill='yellow')
        contact.save(OUT / f'overview_{page+1}.jpg', quality=92)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        selection='One synchronized moment per original scene ID; geometric size ranking followed by visual selection overrides for clearer front/side views',
        selection_overrides=overrides,
        processing='Original RGB ZIP bytes preserved; contact sheets use rectangles and Lanczos resizing only; no generative restoration',
        limitation='Representative frames, not exhaustive eyewear labeling of every person/frame', scenes=records), indent=2)+'\n')

if __name__ == '__main__':
    main()
