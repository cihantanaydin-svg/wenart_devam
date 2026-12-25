#!/bin/bash
# Tools for a fresh cloud session (CPU only): Python packages and LibreDWG 0.14 with one fix. Safe to run again.
# Drawings are read from drawings/<project>/*.dwg (or $CLAY_DRAWINGS), results go to $CLAY_OUT (see OUT in projects/<p>/model.py).
set -euo pipefail
python3 -m pip install -q ezdxf shapely manifold3d trimesh embreex scipy opencv-python-headless pillow numpy bpy \
  --extra-index-url https://download.blender.org/pypi/ || echo "pip install failed: see above"

HOME_DWG="$HOME/.cache/wenart/libredwg"; SRC="$HOME_DWG/src"; COMMIT=d9468ae948b8f07a08efa756c19f8916052358c0
if [ ! -x "$HOME_DWG/bin/dwg2dxf" ]; then
  mkdir -p "$HOME_DWG/bin"; rm -rf "$SRC"
  git clone --quiet --depth 1 --branch 0.14 https://github.com/LibreDWG/libredwg.git "$SRC"
  [ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ] || { echo "LibreDWG: unexpected commit"; exit 1; }
  git -C "$SRC" submodule update --init --depth 1 jsmn >/dev/null 2>&1
  # dxf_block_write moves the caller's loop index past INSERT attributes, so the blocks after such a block went missing in the DXF
  python3 - "$SRC/src/out_dxf.c" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read(); a = "error |= dxf_block_write (dat, obj, mspace, pspace, &i);"
assert s.count(a) == 1
open(p, "w").write(s.replace(a, "{ int j = i; error |= dxf_block_write (dat, obj, mspace, pspace, &j); }"))
PY
  cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDISABLE_WERROR=ON -DENABLE_LTO=OFF -DBUILD_SHARED_LIBS=OFF >/dev/null
  ninja -C "$SRC/build" dwg2dxf >/dev/null
  install -m 0755 "$SRC/build/dwg2dxf" "$HOME_DWG/bin/"; rm -rf "$SRC"
fi
"$HOME_DWG/bin/dwg2dxf" --version | head -1
python3 -c "import bpy, ezdxf, shapely, manifold3d, trimesh, embreex, cv2, scipy; print('python packages ok, blender', bpy.app.version_string)"
