# Data acquisition and processing

This note records how the four global DEMs of the study were obtained, how they were preprocessed
(including the unification of the vertical datum), how the unstable-area mask was built, and how the
global co-registration feeds into the partitioning step. All values given here match `config.py` and
the code in `functions/`.

---

## 1 Data sources

### 1.1 The four DEM products

| Product | Name | Nominal resolution | Native vertical datum | Role |
|---|---|---|---|---|
| COP | Copernicus DEM GLO-30 | 30 m | orthometric, EGM2008 | reference / secondary |
| AW3D30 | ALOS World 3D 30 m | 30 m | orthometric, EGM96 | reference / secondary |
| SRTM | SRTM C-band | 30 m | orthometric, EGM96 | reference / secondary |
| ASTER | ASTER GDEM V3 | 30 m | orthometric, EGM96 | reference / secondary |

Where to obtain them

- Copernicus GLO-30: https://dataspace.copernicus.eu
- AW3D30: https://www.eorc.jaxa.jp/ALOS/en/dataset/aw3ds/aw3ds_e.htm (registration required)
- SRTM C-band: https://e4ftl01.cr.usgs.gov/MEASURES/SRTMGL1.003/
- ASTER GDEM V3: https://lpdaac.usgs.gov/products/astgtmv003/

### 1.2 Glacier outlines

Glacier outlines are taken from the Randolph Glacier Inventory (RGI 6.0,
https://www.glims.org/RGI/) and are used to remove glacier pixels in the masking step. The polygons of
each study area are clipped and stored as `ell_dem/ZTS_RGI_utm45n.shp` (Tianshan), `ice_cj_utm32n.shp`
(Alps) and `RGI70_YX_utm46.shp` (YX).

---

## 2 Preprocessing

The four products differ in projection, vertical datum and grid, so subtracting one from another
directly would mix the datum difference into the terrain difference. Every DEM therefore goes through
the four steps below, and the resulting files are named `_ell_utm<zone>`, for example
`cop_ell_utm45n.tif`.

### 2.1 Step 1: unify the vertical datum

The products do not share a vertical datum. Copernicus is orthometric with respect to the EGM2008
geoid, the other three with respect to EGM96. Over the Tibetan Plateau and the Alps the two geoids
differ by up to several tens of metres, and if this difference were left in the data it would be
absorbed by the vertical component of the Nuth and Kääb fit and would bias the offset estimated in
every partition.

All products are therefore converted to **WGS84 ellipsoidal heights**,

```
h = H + N
```

where `H` is the original orthometric height, `N` the geoid undulation at the point and `h` the
ellipsoidal height.

- `N` is computed from the EGM96 15 arc-minute grid and from the EGM2008 model respectively. SRTM,
  AW3D30 and ASTER use the EGM96 undulation, Copernicus uses EGM2008, so that no product is converted
  with the wrong reference.
- The conversion can be done with `gdalwarp` on a geoid grid, or with `pyproj` and a geoid grid
  supplied by the user.
- After the conversion the difference of `h` at a given pixel is the terrain difference itself,
  together with the measurement errors, and no longer contains a datum offset.

### 2.2 Step 2: unify the projection

Each product is reprojected to a common UTM zone,

| Study area | Projection | EPSG |
|---|---|---|
| Tianshan (ZTS) | UTM 45N | 32645 |
| Yarlung Tsangpo (YX) | UTM 46N | 32646 |
| Alps | UTM 32N | 32632 |

with bilinear resampling and a pixel size of **30 m**.

### 2.3 Step 3: unify the grid

The two DEMs of a pair must also be aligned pixel by pixel, that is, same CRS, same affine transform
and same number of rows and columns. The grid of the reference DEM is used as the template,
`reproject(match=ref)` is applied to the secondary DEM, and both are clipped to their intersection.

The Tianshan pair has 3778 x 2794 pixels, of which 9,968,172 are valid (about 94 per cent), the
remaining ones being flagged as -9999.

### 2.4 Step 4: quality check

Before use, every DEM is checked for three things, that the CRS is the required UTM zone, that the
pixel is 30 m, and that the elevation range is plausible (about 1040 to 5180 m in the Tianshan). A
file that fails any of them goes back to the previous step, so that no statistic is computed on a
wrong grid.

---

## 3 The unstable-area mask

The mask removes the pixels whose elevation difference is not trustworthy and those whose terrain does
not satisfy the conditions of the Nuth and Kääb model, so that only stable terrain enters the
co-registration and the evaluation. The implementation is `build_ice_slope_le90_mask` in
`functions/make_unstable_mask.py`, and it intersects three layers.

### 3.1 Layer 1: data validity

```
valid = isfinite(dh) & isfinite(slope)
```

`dh` is the elevation difference between the reference and the secondary DEM, and `slope` is computed
from the reference DEM in degrees. A pixel that is void in either DEM is removed.

### 3.2 Layer 2: spatial criteria

```
spatial_ok = (~glacier) & (slope_min <= slope <= slope_max)
```

- **Glaciers** are removed, since elevation changes on ice are not controlled by the terrain;
- **Slope** is kept between 10 and 50 degrees. The lower bound follows from the Nuth and Kääb
  equation `dh = tan(alpha)(sin(psi) dE + cos(psi) dN) + dZ`, in which the horizontal terms are
  scaled by `tan(alpha)`, so that the system becomes ill conditioned on gentle terrain and the
  solution over plains and basin floors is not reliable. The upper bound removes cliffs, shadowed
  areas and mismatched terrain.

### 3.3 Layer 3: the statistical criterion

On the pixels that pass the first two layers,

```
med  = median(dh)
NMAD = 1.4826 * median(|dh - med|)
stat_ok = |dh - med| <= 1.645 * NMAD
```

The factor 1.4826 converts the median absolute deviation to an equivalent standard deviation, and
1.645 corresponds to the 90 per cent two-sided interval of a normal distribution. Since the elevation
difference is heavy tailed the fraction actually retained is lower than 90 per cent, about 79 per
cent in the Tianshan, and this layer mainly removes the few extreme outliers.

### 3.4 Intersection of the three layers

```
keep = valid & spatial_ok & stat_ok
```

The result is a binary raster, 1 for stable terrain and 0 for a pixel that has an elevation
difference but was removed by one of the criteria, while the void areas remain masked and are drawn
as white. About 6.22 million pixels are retained in the Tianshan, 59 per cent of the scene.

`PNG/Global_correction/unstable.png` shows this mask, light green for retained pixels, light blue for
removed ones and black lines for the glacier outlines.

---

## 4 Global co-registration

With the mask in place the secondary DEM is first aligned as a whole to the reference DEM with the
global Nuth and Kääb model, which removes the overall translation and vertical offset so that the
residual inside a partition only reflects the spatially varying part of the error,

```
nuth_kaab = xdem.coreg.NuthKaab()
aligned   = nuth_kaab.fit_and_apply(ref, sec, inlier_mask=mask)
```

The fit uses the masked pixels only and returns three components, `shift_x`, `shift_y` and `shift_z`,
which are applied to the whole secondary DEM and written to
`PNG/Global_correction/Global_correction.tif`. Every subsequent step, the partitioning, the offset
estimation and the evaluation, reads this co-registered DEM.

---

## 5 Link to the following steps

The processing ends here and the method of the paper takes over

```
Global_correction.ipynb            global co-registration, mask, deviation maps
Standard_quadtree_correction-Copy2.ipynb             standard quadtree, 256 px
Aspect-constrained_quadtree_correction-Copy2.ipynb   aspect-constrained quadtree, 256 px
Aspect-constrained_Bottom-up_correction-Copy2.ipynb  aspect-constrained bottom-up
Spatial_error_structure.ipynb      semivariograms of the six residual fields
```

Every method notebook contains the full chain, partitioning, per-partition Nuth and Kääb estimation,
thin-plate spline interpolation of the offsets into a continuous deformation field with a smoothing
of 0.1, application of the correction, metrics and figures.

---

## 6 Parameters at a glance

| Step | Parameter | Value |
|---|---|---|
| Projection | UTM zone | 45N (Tianshan), 46N (YX), 32N (Alps) |
| Grid | pixel size | 30 m |
| Mask | slope range | 10 to 50 degrees |
| Mask | MAD interval | 1.645 x NMAD |
| Global co-registration | model | Nuth and Kääb, iterative |
| Partitioning | minimum block | 256 px |
| Deformation field | interpolation | thin-plate spline, smoothing 0.1 |

---

## 7 Reproducing the results

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the five notebooks in the order given in `README.md` to obtain all results. To work on another
study area, change `COP_PATH`, `AW3D_PATH`, `GLA_SHP` and the output directories in `config.py`; the
code itself does not need to be modified.
