#!/usr/bin/env python3
"""Regenerate the selected residual expert and a separate held-out probe report.
Requires extended-precision long double (x86-64 Linux), NumPy, SciPy, C++17.
The shipped coefficients require no training or Python dependencies at runtime.
"""
from pathlib import Path
import json, subprocess, os
import numpy as np
R=Path(__file__).resolve().parents[1]
if np.finfo(np.longdouble).nmant < 63:
    raise SystemExit('Teacher needs extended precision long double; use x86-64 Linux or the shipped coefficients.')
subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',str(R/'tools/labels.cpp'),'-o',str(R/'tools/labels.so')],check=True)
import train_expert as t
c=t.fit(16,32,5)
t.export(c,R/'include/fastlambert_v2/expert_16_32_5.hpp')
rng=np.random.default_rng(202611011340)
q=rng.uniform(0,.4,100000);z=rng.uniform(0,4,100000)
q=np.r_[q,np.full(1000,.4),np.full(1000,1e-10),np.linspace(.000001,.4,1000)]
z=np.r_[z,np.linspace(.00001,4,1000),np.linspace(.00001,4,1000),np.full(1000,4.)]
e=t.check(q,z,t.evaluate(c,q,z))
r={'cases':len(e),'seed':202611011340,'coefficient_bytes':c.nbytes,'degree':5,'grid':[16,32],'max_relative_tof_residual':float(e.max()),'p99':float(np.quantile(e,.99)),'fraction_below_2e15':float(np.mean(e<=2e-15)),'fraction_below_8e15':float(np.mean(e<=8e-15))}
(R/'results/expert_regeneration.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
