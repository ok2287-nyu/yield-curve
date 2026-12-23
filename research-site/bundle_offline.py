"""Validate and bundle local synthetic traces so file:// previews work offline.

Only run on exporter-generated trace JSONs. The output stays in ignored runs/;
HTTP deployments use individual JSONs, not this executable local bundle.
"""
import base64
import io
import json
import math
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent / 'runs'


def main():
    bundle = {}
    for path in sorted(ROOT.glob('*/*/*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        assert d['schema'] == 1 and d['source'] == 'independent-synthetic' and d['dt'] == .2
        assert d['rasterizer'] in ('opencv', 'pillow-synthetic-fallback')
        assert d['scene'] == path.parent.parent.name and d['encoder'] == path.parent.name
        assert d['anchor']['checkpoint_sha256'] != d['v4']['checkpoint_sha256']
        mode = d['kind']
        key = d['action'] if mode == 'forecast' else d['referee']
        assert path.name == f'{mode}-{key}.json'
        for recipe in ('anchor', 'v4'):
            r = d[recipe]
            assert len(r['frames']) == 21 if mode == 'forecast' else 2 <= len(r['frames']) <= 31
            for frame in r['frames']:
                assert math.isfinite(frame['speed']) and frame['speed'] >= 0
                prefix, png = frame['png'].split(',', 1)
                assert prefix == 'data:image/png;base64'
                with Image.open(io.BytesIO(base64.b64decode(png, validate=True))) as im:
                    assert im.size == (64,64) and im.format == 'PNG'
                    im.verify()
        assert d['anchor']['frames'][0]['png'] == d['v4']['frames'][0]['png'], 'different initial observations'
        bundle[path.relative_to(ROOT).as_posix()] = d
    if not bundle:
        raise SystemExit('No trace files to bundle.')
    tmp = ROOT / 'offline.tmp'
    tmp.write_text('globalThis.YIELD_OFFLINE_RUNS='+json.dumps(bundle, allow_nan=False, separators=(',',':'))+';\n', encoding='utf-8')
    tmp.replace(ROOT/'offline.js')
    print(f'Validated {len(bundle)} comparisons; wrote local runs/offline.js')

if __name__ == '__main__': main()
