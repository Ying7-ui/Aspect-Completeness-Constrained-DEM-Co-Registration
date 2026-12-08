# Data sources

The two DEMs used in this repository are not redistributed here. They can be obtained
from their providers and must be placed in `ell_dem/` with the following names.

| File | Product | Source |
|---|---|---|
| `cop_ell_utm45n.tif` | Copernicus DEM GLO-30 | https://dataspace.copernicus.eu |
| `aw3d_ell_utm45n.tif` | ALOS World 3D 30 m (AW3D30) | https://www.eorc.jaxa.jp/ALOS/en/dataset/aw3ds/aw3ds_e.htm |
| `ZTS_RGI_utm45n.shp` | Randolph Glacier Inventory outlines | https://www.glims.org/RGI/ |

Both DEMs must be reprojected to UTM zone 45N on a 30 m grid and converted to ellipsoidal
heights before use, as described in the manuscript. The glacier outlines are used unchanged.

The GeoTIFF files under `PNG/` are products of the notebooks and are regenerated when the
notebooks are executed, so they are excluded from the repository by `.gitignore`.
