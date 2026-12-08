# config.py
from pathlib import Path

DATA_ROOT = Path("/home/gww/Paper_X5/Comment7")
ELL_DEM   = DATA_ROOT / "ell_dem"
Funtions_DIR    = DATA_ROOT / "funtions"
PNG_Global_correction_DIR  = DATA_ROOT / "PNG/Global_correction"
# PNG_Standard_quadtree_correction_DIR  = DATA_ROOT / "PNG/Standard_quadtree_correction"
# PNG_Aspect_constrained_quadtree_correction_DIR = DATA_ROOT / "PNG/Aspect-constrained_quadtree_correction"
# PNG_Aspect_constrained_Bottom_up_correction_DIR = DATA_ROOT / "PNG/Aspect-constrained_Bottom-up_correction"
# PNG_Aspect_constrained_Bottom_up_correction_new_DIR = DATA_ROOT / "PNG/Aspect-constrained_Bottom-up_correction_new"
# Copy2：分块偏移 → 平滑连续场 → 全局校正
PNG_Standard_quadtree_correction_Copy2_DIR = DATA_ROOT / "PNG/Standard_quadtree_correction_Copy2"
PNG_Aspect_constrained_quadtree_correction_Copy2_DIR = DATA_ROOT / "PNG/Aspect-constrained_quadtree_correction_Copy2"
PNG_Aspect_constrained_Bottom_up_correction_Copy2_DIR = DATA_ROOT / "PNG/Aspect-constrained_Bottom-up_correction_Copy2"
PNG_Spatial_error_structure_DIR = DATA_ROOT / "PNG/Spatial_error_structure"

AW3D_PATH = ELL_DEM / "aw3d_ell_utm45n.tif"
COP_PATH  = ELL_DEM / "cop_ell_utm45n.tif"
GLA_SHP   = ELL_DEM / "ZTS_RGI_utm45n.shp"
Global_correction_path = PNG_Global_correction_DIR / "Global_correction.tif"
