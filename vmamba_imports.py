import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VMAMBA_COMMIT = '2ed52ead062a51a64521ed3871d52914bf532876'
VMAMBA_ROOT = Path(os.environ.get('VMAMBA_ROOT', ROOT / 'third_party/VMamba')).expanduser().resolve()
DATASET = Path(os.environ.get('IMAGENET_ROOT', ROOT / 'data/imagenet')).expanduser().resolve()
CHECKPOINT_DIR = Path(os.environ.get('VMAMBA_CHECKPOINT_DIR', ROOT / 'checkpoints')).expanduser().resolve()
RESULTS = Path(os.environ.get('VMAMBA_RESULTS_DIR', ROOT / 'results')).expanduser().resolve()

if not (VMAMBA_ROOT / '.git').exists() or not (VMAMBA_ROOT / 'classification/models/vmamba.py').is_file():
    raise ImportError(f'Set VMAMBA_ROOT to the official VMamba checkout at {VMAMBA_COMMIT} (found {VMAMBA_ROOT})')
revision = subprocess.check_output(['git', '-C', str(VMAMBA_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
if revision != VMAMBA_COMMIT:
    raise ImportError(f'Expected VMamba {VMAMBA_COMMIT}, found {revision} in {VMAMBA_ROOT}')

# The upstream classification scripts use top-level config, data and models imports.
classification = VMAMBA_ROOT / 'classification'
for name in ('config', 'data', 'models'):
    if name not in sys.modules:
        continue
    source = getattr(sys.modules[name], '__file__', None)
    if not source or not Path(source).resolve().is_relative_to(classification):
        raise ImportError(f'{name} already loaded from outside {classification}')
sys.path.insert(0, str(classification))

from models import build_model, csms6s
from models.vmamba import LayerNorm2d, Linear2d, SS2D, cross_merge_fn, cross_scan_fn, selective_scan_fn
