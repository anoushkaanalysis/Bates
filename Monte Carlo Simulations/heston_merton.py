''' Heston Merton Similation: 1st go
ts might suck lol but its first go igig
don't change code, if smth is wrong tell me and i'll change.
(Kendrick u can change ts lol)
'''

import numpy as np
from scipy.linalg import cholesky
import matplotlib.pyplot as plt
import matplotlib

matoplotlib.rcparams["figure.figsize"]=(12,5)
import ipywidgets as widgets
from IPython.display import display, clear_output

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Protocol, Sequence
from scipy import special, stats

all_variabletypes = [
    "HestonMertonParameters"
    "SimConfig"
    "SimResults"
    "ScenarioSet"
    "RegimePathSource"
    "MarkovRegimePath"
    "FixedRegimePath"
    "HestonMertonSimulator"
    "RegimeConditionalCalibrator"
    "NearestPSDCorrelation"
    "RescaleDriftsToTarget"
]
_eps=1e-12
''' distribution helpers & kendall's tau framework (correlation matrix)'''
R=np.asarray(R+R.T)
w, V=np.linalg.eigh(R)
A=(v*w)@V.T
d=np.sqrt(np.clip(np.diag(A),_eps,None))
