"""Read-only import probe. Run in a freshly activated environment with -B."""
import importlib
import importlib.metadata
import platform
from pathlib import Path
import sys
import traceback

print('Python',platform.python_version(),sys.executable,flush=True)
for pattern in ('python-3.*','numpy-*','opencv-*','py-opencv-*','libopencv-*','gtsam-*'):
    for f in sorted((Path(sys.prefix)/'conda-meta').glob(pattern+'.json')):
        print(f.name)
for pkg in ('numpy','opencv-python','opencv-contrib-python','gtsam'):
    try:
        print(pkg,importlib.metadata.version(pkg))
    except importlib.metadata.PackageNotFoundError:
        pass
ok = True
for name in sys.argv[1:]:
    try:
        m = importlib.import_module(name)
        print('Imported',name,getattr(m,'__version__','see package metadata'),m.__file__,flush=True)
        if name=='gtsam':
            print('Pose3 identity',m.Pose3().matrix(),flush=True)
    except Exception:
        traceback.print_exc()
        ok = False
sys.exit(0 if ok else 1)
