from __future__ import annotations

import importlib
import platform
import sys

print('Python:', sys.version.replace('\n', ' '))
print('Platform:', platform.platform())

for pkg in ['numpy', 'cv2', 'skimage', 'tifffile', 'flask']:
    try:
        mod = importlib.import_module(pkg)
        version = getattr(mod, '__version__', 'imported')
        print(f'{pkg}: {version}')
    except Exception as e:
        print(f'{pkg}: NOT OK -> {e}')

try:
    import torch
    print('torch:', torch.__version__)
    print('torch cuda available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('cuda device count:', torch.cuda.device_count())
        print('cuda device 0:', torch.cuda.get_device_name(0))
except Exception as e:
    print('torch: NOT OK ->', e)

try:
    import micro_sam
    print('micro_sam: imported successfully')
except Exception as e:
    print('micro_sam: NOT INSTALLED or import failed ->', e)
