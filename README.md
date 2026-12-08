# Reproducible material: partitioned DEM co-registration (central Tianshan)

Code and data for the co-registration experiments of the manuscript, restricted to the
central Tianshan pair (Copernicus GLO-30 as reference, AW3D30 as secondary DEM). The
Alps and YX pairs follow the same directory layout and the same code.

## Contents

```
config.py                     paths and DEM filenames (edit here for another pair)
funtions/                     library: mask, partitioning, offsets, field, metrics, plots
ell_dem/                      input DEMs (30 m, ellipsoidal heights, UTM 45N) + glacier outlines
PNG/                          outputs, one subdirectory per configuration
Global_correction.ipynb       global Nuth-Kaab registration, stable mask, deviation maps
Standard_quadtree_correction-Copy2.ipynb          standard quadtree, min size 256 px
Aspect-constrained_quadtree_correction-Copy2.ipynb aspect-constrained quadtree, 256 px
Aspect-constrained_Bottom-up_correction-Copy2.ipynb aspect-constrained bottom-up
Spatial_error_structure.ipynb semivariograms of the six residual fields
docs/data_acquisition_and_processing.md  data sources, vertical datum, unstable mask, parameters
docs/数据获取与处理说明.md               the same note in Chinese
```

## Environment

Python 3.11 or later with

```
xdem geoutils rasterio numpy scipy pandas matplotlib scikit-gstat jupyter
```

The versions used for the paper are listed in `requirements.txt`.

## How to run

Execute the notebooks in this order from this directory

```
jupyter notebook
```

1. `Global_correction.ipynb` writes `PNG/Global_correction/Global_correction.tif`, which every
   other notebook reads.
2. the three partitioning notebooks write the partitions, the offsets, the deformation field
   and the corrected residuals.
3. `Spatial_error_structure.ipynb` collects the six residual fields and draws the variograms.

To reproduce another pair, point `config.py` to the corresponding rasters and re-run the same
notebooks. No parameter is region specific.

## Parameters

| Step | Parameter | Value |
|---|---|---|
| stable terrain | minimum slope of a kept pixel | 10 degrees |
| stable terrain | maximum slope of a kept pixel | 50 degrees |
| stable terrain | MAD interval factor | 1.645 |
| standard quadtree | minimum block | 256 px |
| standard quadtree | mean slope above which a block is split | 5 degrees |
| standard quadtree | heterogeneity threshold | 0.01 |
| standard quadtree | minimum valid ratio | 0.25 |
| aspect-constrained quadtree | minimum block | 256 px |
| aspect-constrained quadtree | balance threshold | 0.25 |
| aspect-constrained quadtree | minimum balanced pairs | 2 |
| aspect-constrained quadtree | minimum balanced children | 2 |
| aspect-constrained quadtree | maximum merged area | 300000 px |
| bottom-up | atom size | 16 px |
| bottom-up | area range | 10000 to 65000 px |
| bottom-up | compactness weight (see note) | 0.3 |
| deformation field | thin-plate spline, smoothing | 0.1 |

### Note on the compactness weight

The bottom-up growth scores each candidate cell with

```
score = balance_gain - w_comp * distance / radius
```

where `balance_gain` is the increase in the number of balanced opposite aspect pairs produced by
adding the cell, `distance` is the distance from the centroid of the growing region to the cell, and
`radius = sqrt(area / pi)`. The weight therefore fixes the price of elongation. With `w_comp = 0`
the region grows towards whichever far cell best completes the aspect distribution, which produces
long tendrils, and with a large value the region stays compact but needs more area to become
balanced. The value used here is `0.3`.

## Data

The two DEMs are redistributed here in ellipsoidal heights on a 30 m UTM grid. Their original
sources are the Copernicus GLO-30 product of the Copernicus DEM and the ALOS World 3D 30 m
product. The glacier outlines are taken from the Randolph Glacier Inventory.

## Licence

Code: MIT. Data: the terms of the original DEM providers.
