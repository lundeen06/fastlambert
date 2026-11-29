#!/usr/bin/env python3
"""Fetch pinned public benchmark references and compile the real ivLam2 solver.

Requires internet access, Python 3, a GNU Fortran compiler, and a C++17 compiler.
Does not install packages or modify system directories. Downloaded references are
benchmark dependencies; they are not part of fastlambert's core implementation.
"""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile

HERE=Path(__file__).resolve().parent
THIRD=HERE/'third_party'
IVLAM_URL='https://zenodo.org/records/18102116/files/ivLamV2p50_739981p74401.zip'
IVLAM_SHA='bf5e3498b5ca2255ad6b051143fd47d8d619122dcaa6285a9e99f8e4731c4fcd'
PYKEP_URL='https://raw.githubusercontent.com/esa/pykep/bb3ac329decb3a31b6cdc3ac308260b1005d9cbc/src/lambert_problem.cpp'
PYKEP_SHA='1c6df6a2a39f0ae84a50bfb8c9a74a81c940b47684665b8a9259b92851a63094'

def fetch(url,path,sha=None):
    if path.exists() and (sha is None or hashlib.sha256(path.read_bytes()).hexdigest()==sha):
        return
    print('Downloading',url,flush=True)
    request=urllib.request.Request(url,headers={'User-Agent':'fastlambert-reference-benchmark/1.0'})
    with urllib.request.urlopen(request,timeout=60) as response:
        payload=response.read()
    if sha and hashlib.sha256(payload).hexdigest()!=sha:
        raise RuntimeError('SHA-256 mismatch for '+url)
    path.write_bytes(payload)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fortran',help='GNU Fortran compiler executable')
    args=ap.parse_args()
    fc=args.fortran or shutil.which('gfortran') or shutil.which('gfortran-13')
    # Reuse the local compiler used in the recorded run when present.
    local=THIRD/'toolchain/usr/bin/gfortran-13'
    if fc is None and local.exists():fc=str(local)
    if fc is None:
        raise SystemExit('GNU Fortran compiler missing; install gfortran or pass --fortran PATH.')
    THIRD.mkdir(parents=True,exist_ok=True)
    fetch(IVLAM_URL,THIRD/'ivLamV2p50.zip',IVLAM_SHA)
    fetch(PYKEP_URL,THIRD/'pykep_lambert_problem.cpp',PYKEP_SHA)
    fetch('https://www.mozilla.org/media/MPL/2.0/index.txt',THIRD/'PYKEP_LICENSE.txt')
    with zipfile.ZipFile(THIRD/'ivLamV2p50.zip') as archive:
        for member in archive.namelist():
            parts=Path(member).parts
            if Path(member).is_absolute() or '..' in parts:
                raise RuntimeError('Unsafe archive member: '+member)
        archive.extractall(THIRD/'ivLam2')
    source_dir=THIRD/'ivLam2/ivLamV2p50_739981p74401/fortranInterface'
    original=source_dir/'ivLamRuntimeV2p50_739981p74401.f90'
    cleaned=source_dir/'ivLamRuntime_clean.f90'
    cleaned.write_bytes(original.read_bytes().replace(b'\r',b'').replace(b'\x1a',b''))
    command=[fc,'-O3','-march=native','-ffree-line-length-none','-c',cleaned.name,'-o','ivLamRuntime.o']
    print('Compiling unmodified ivLam2 numerical code:',*command,flush=True)
    subprocess.run(command,cwd=source_dir,check=True)
    subprocess.run([sys.executable,str(HERE/'extract_pykep_kernel.py')],check=True)
    print('Reference object:',source_dir/'ivLamRuntime.o')
    print('Coefficient file:',source_dir/'ivLamTree_20210202_160219_i2d8.bin')
    print('Licenses: ivLam2 GPL-3.0-or-later; extracted PyKEP source MPL-2.0.')

if __name__=='__main__':main()
