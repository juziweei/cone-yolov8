#!/usr/bin/env bash
set -euo pipefail

echo "[check] Python: $(python3 --version)"

python3 - <<'PY'
import importlib, sys

mods = ["torch", "torchvision", "torchaudio", "cv2", "yaml", "numpy"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        ver = getattr(mod, "__version__", "unknown")
        print(f"[ok] {m}: {ver}")
    except Exception as e:
        print(f"[missing] {m}: {e}")

try:
    import torch
    print(f"[torch] cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[torch] cuda_device={torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"[warn] torch cuda check failed: {e}")
PY

if python3 - <<'PY'
import importlib.util,sys
sys.exit(0 if importlib.util.find_spec('ultralytics') else 1)
PY
then
  echo "[ok] ultralytics already installed"
else
  echo "[action] ultralytics missing -> install without dependencies to avoid torch changes"
  python3 -m pip install --user --no-deps ultralytics==8.4.7
fi

echo "[done] no torch package was installed or upgraded by this script."
