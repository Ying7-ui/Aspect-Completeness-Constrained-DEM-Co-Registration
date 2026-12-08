#!/usr/bin/env bash
# 依次执行全部 notebook，输出写入 PNG/
set -e
for nb in Global_correction \
          Standard_quadtree_correction-Copy2 \
          Aspect-constrained_quadtree_correction-Copy2 \
          Aspect-constrained_Bottom-up_correction-Copy2 \
          Spatial_error_structure ; do
    echo "== $nb"
    jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
echo "done"
