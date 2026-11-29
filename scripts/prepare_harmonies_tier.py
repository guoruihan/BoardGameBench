"""Reproduce the frozen Harmonies weak binary from the existing P0 sources."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from boardbench.families.evaluate import file_hash
from boardbench.families.white_box_harmonies_tiers import WEAK_SHA256


SOURCE_HASHES = {
    'p0.cpp': '2689665a8fc2857cf1920f8029cbf1edaf0d1134dea0b50b6ba3ef6991c14a6b',
    'catalog.h': '4a2cd5a33319de53bf19276e79502b82d50f8ac70bba4343903b76d5fc4a2bd0',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('p0_root', type=Path, help='Original pinned P0 source directory')
    parser.add_argument('out', type=Path, help='New directory for the generated source and binary')
    parser.add_argument('--compiler', default='g++')
    args = parser.parse_args()
    for name, expected in SOURCE_HASHES.items():
        if file_hash(args.p0_root / name) != expected:
            parser.error(f'Frozen P0 source changed: {name}')
    source = (args.p0_root / 'p0.cpp').read_text()
    original = 'ctx.future=futureValue(remaining);'
    if source.count(original) != 1:
        parser.error('Expected one root future valuation')
    source = source.replace(original, 'ctx.future=0.0f*futureValue(remaining);')
    with TemporaryDirectory() as temp:
        temp = Path(temp)
        (temp / 'immediate.cpp').write_text(source)
        subprocess.run([args.compiler, '-std=c++17', '-O3', '-mpopcnt', '-DNDEBUG',
                        str(temp / 'immediate.cpp'), '-I', str(args.p0_root.resolve()),
                        '-o', str(temp / 'immediate')], check=True)
        if file_hash(temp / 'immediate') != WEAK_SHA256:
            parser.error('Build differs from the calibrated binary. Use the frozen artifact or g++ 9.4.0.')
        args.out.mkdir(parents=True)
        for name in ('immediate', 'immediate.cpp'):
            shutil.copy2(temp / name, args.out / name)
    print(WEAK_SHA256, args.out / 'immediate')


if __name__ == '__main__':
    main()
