#!/usr/bin/env python3
"""Build pinned benchmark references. Requires Linux, GCC and GNU Fortran.
Bundled source archives are reused; no downloads when archive hashes match.
The benchmark links GPL ivLam2. This does not affect the standalone MIT core.
"""
from pathlib import Path
import os, subprocess, sys
R=Path(__file__).resolve().parents[1]; CXX=os.environ.get('CXX','c++'); FC=os.environ.get('FC','gfortran')
def run(cmd,cwd=R):
 print(' '.join(map(str,cmd)),flush=True);subprocess.run(list(map(str,cmd)),cwd=cwd,check=True)
def main():
 v1=R/'references/v1';fat=R/'references/gooding';bench=R/'bench'
 run([sys.executable,v1/'bench/fetch_references.py','--fortran',FC]);run([sys.executable,fat/'build.py','--fortran',FC])
 run(['make','build/libfastlambert.so'],v1)
 iv=v1/'bench/third_party/ivLam2/ivLamV2p50_739981p74401/fortranInterface'
 run([CXX,'-O3','-march=native','-std=c++17','-DENABLE_GOODING','-DENABLE_FAT_IZZO','-I'+str(v1/'include'),'-I'+str(R/'include'),bench/'compare.cpp',iv/'ivLamRuntime.o',fat/'fat_reference.o','-lgfortran','-lquadmath','-lmvec','-lm','-o',bench/'compare'])
 pic=bench/'reference_pic';pic.mkdir(exist_ok=True)
 run([FC,'-O3','-march=native','-fPIC','-ffree-line-length-none','-c',iv/'ivLamRuntime_clean.f90','-o','iv.o'],pic)
 files=['kind_module.F90','numbers_module.f90','vector_module.f90','lambert_module_runtime.f90','gooding_fixed.f90','c_adapter.f90']
 run([FC,'-O3','-march=native','-fPIC','-ffree-line-length-none','-c',*[fat/f for f in files]],pic)
 run([CXX,'-O3','-march=native','-std=c++17','-shared','-fPIC','-include','cmath',bench/'ref_api.cpp',*[pic/f for f in ['iv.o','kind_module.o','numbers_module.o','vector_module.o','lambert_module_runtime.o','gooding_fixed.o','c_adapter.o']],'-lgfortran','-lquadmath','-o',bench/'references.so'])
 print('Reference data:',iv/'ivLamTree_20210202_160219_i2d8.bin')
if __name__=='__main__':main()
