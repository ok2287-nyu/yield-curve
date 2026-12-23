"""Build an allowlisted static deployment bundle of the validated ViT demo.

This does not publish anything. Do not deploy until the team approves the
synthetic outputs. Real data, checkpoint files and local cache paths are never copied.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from bundle_offline import main as validate_and_bundle

SOURCE = Path(__file__).resolve().parent
SCENES = ('following', 'bend', 'clear', 'crossing')
RUN_NAMES = ('forecast-brake.json', 'forecast-coast.json', 'forecast-go.json', 'drive-scripted.json')


def build(out):
    validate_and_bundle()
    expected = {f'{scene}/vit/{name}' for scene in SCENES for name in RUN_NAMES}
    bundle = json.loads((SOURCE/'runs'/'offline.js').read_text(encoding='utf-8').removeprefix('globalThis.YIELD_OFFLINE_RUNS=').rstrip().removesuffix(';'))
    if not expected <= bundle.keys():
        raise ValueError('All sixteen ViT runs must be present')
    paths = ['index.html', 'style.css', 'app.js'] + [f'runs/{key}' for key in sorted(expected)]
    # Rebuild the offline companion from only the exact allowlisted ViT runs.
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root=Path(temp)
        for rel in paths:
            dst=root/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(SOURCE/rel,dst)
        (root/'runs'/'offline.js').write_text('globalThis.YIELD_OFFLINE_RUNS='+json.dumps({k:bundle[k] for k in sorted(expected)},allow_nan=False,separators=(',',':'))+';\n',encoding='utf-8')
        (root/'.nojekyll').touch()
        manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file()}
        (root/'manifest.json').write_text(json.dumps({'source':'independent-synthetic','encoder':'vit','comparisons':16,'files':manifest},indent=2)+'\n',encoding='utf-8')
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in sorted(root.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(manifest)|{'manifest.json'}
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
    print(f'Verified {out.name}: {len(manifest)} static files plus manifest, 16 comparisons, {out.stat().st_size} bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args();out=a.out.resolve();out.parent.mkdir(parents=True,exist_ok=True);build(out)
