#!/usr/bin/env python3
"""Build pinned FAT Gooding/Izzo references from bundled BSD-licensed sources.

The original public routines retain their numerical code and allocations. The
additional fixed-output Gooding variant changes only the wrapper's output
storage and fixes multi_revs=0 at compile time; its numerical expressions and
inner Gooding routines are unchanged.
"""
from pathlib import Path
import argparse
import re
import shutil
import subprocess

HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fortran',default=shutil.which('gfortran') or shutil.which('gfortran-13'))
    ap.add_argument('--compiler-prefix',help='Optional -B path for an extracted compiler')
    args=ap.parse_args()
    if not args.fortran:raise SystemExit('GNU Fortran required; use --fortran PATH')
    s=(HERE/'lambert_module.f90').read_text()
    s=re.sub(r'^\s*public\s*::\s*lambert_test\s*$','',s,flags=re.M|re.I)
    s=re.sub(r'^\s*subroutine lambert_test\(\).*?^\s*end subroutine lambert_test\s*$','',s,flags=re.M|re.S|re.I)
    (HERE/'lambert_module_runtime.f90').write_text(s)
    start=s.index('    subroutine solve_lambert_gooding(')
    end=s.index('    end subroutine solve_lambert_gooding',start)+len('    end subroutine solve_lambert_gooding')
    fixed=s[start:end].replace('solve_lambert_gooding','solve_lambert_gooding_fixed')
    fixed=fixed.replace('long_way,multi_revs,v1,v2,status_ok','long_way,v1,v2,status_ok')
    fixed=re.sub(r'integer,intent\(in\)\s*:: multi_revs[^\n]*','integer,parameter :: multi_revs=0',fixed)
    fixed=fixed.replace('real(wp),dimension(:,:),allocatable,intent(out)','real(wp),dimension(3,1),intent(out)')
    fixed=re.sub(r'^\s*allocate\(v[12]\(3,n_solutions\)\)\s*$','',fixed,flags=re.M)
    fixed_module='module gooding_fixed_module\nuse kind_module, only: wp\nuse numbers_module\nuse vector_module, only: cross,unit,ucross\nimplicit none\ncontains\n'+fixed+'\nend module gooding_fixed_module\n'
    (HERE/'gooding_fixed.f90').write_text(fixed_module)
    cmd=[args.fortran]
    if args.compiler_prefix:cmd.append('-B'+args.compiler_prefix)
    cmd+=['-O3','-march=native','-ffree-line-length-none','-c','kind_module.F90',
          'numbers_module.f90','vector_module.f90','lambert_module_runtime.f90',
          'gooding_fixed.f90','c_adapter.f90']
    subprocess.run(cmd,cwd=HERE,check=True)
    subprocess.run(['ld','-r','-o','fat_reference.o','kind_module.o','numbers_module.o',
                    'vector_module.o','lambert_module_runtime.o','gooding_fixed.o','c_adapter.o'],cwd=HERE,check=True)
    print(HERE/'fat_reference.o')

if __name__=='__main__':main()
