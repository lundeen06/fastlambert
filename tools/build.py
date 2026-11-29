#!/usr/bin/env python3
"""Build the core; never downloads or installs anything. No Fortran required."""
from pathlib import Path
import argparse, ctypes.util, os, platform, subprocess
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--portable',action='store_true'); ap.add_argument('--cxx',default=os.environ.get('CXX','c++')); args=ap.parse_args()
    system=platform.system(); native=[] if args.portable else ['-march=native']
    macros=subprocess.check_output([args.cxx,*native,'-dM','-E','-x','c++','-'],input=b'').decode()
    avx=(not args.portable and system=='Linux' and ctypes.util.find_library('mvec') is not None and all(x in macros for x in ('__AVX512F__','__AVX512DQ__','__AVX512VL__')))
    build=ROOT/'build';build.mkdir(exist_ok=True)
    suffix='dylib' if system=='Darwin' else 'so'
    cmd=[args.cxx,'-O3',*native,'-std=c++17','-fPIC','-dynamiclib' if system=='Darwin' else '-shared','-I'+str(ROOT/'include'),str(ROOT/'src/scalar_api.cpp'),str(ROOT/'src'/('batch_api.cpp' if avx else 'portable_batch_api.cpp')),'-o',str(build/f'libfastlambert2.{suffix}')]
    if avx:cmd+=['-lmvec','-lm']
    print(' '.join(cmd),flush=True); subprocess.run(cmd,check=True)
    (build/'backend.txt').write_text('AVX-512 / glibc libmvec\n' if avx else 'portable scalar\n')
    print('Backend:',(build/'backend.txt').read_text().strip())
if __name__=='__main__':main()
