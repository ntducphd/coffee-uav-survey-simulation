# UAV survey simulation for intercropped coffee

Python code for simulating UAV flight paths and image coverage in intercropped coffee plots.

## Run with Python 3.13

```sh
python -m pip install -r requirements.txt
python run_workflow.py
python run_workflow.py check
```

## Analyses under map error (v1.1.0)

```sh
python map_error/run.py
```

Extra fine exposures are placed greedily on a priority map that is displaced and dilated, or rasterised at the pixel
size and positional error of Google Earth, Sentinel-2 and Landsat 8, and scored on the true priority area. The run
writes `outputs/map_error/placement_robustness.csv` and `outputs/map_error/sensor_ladder.csv` and checks both against
the published tables (`map_error/sha256.json`). These are the analyses of Sections 2.3 and 3.2 of the CMA paper,
version 4. No farm image is used.

[Methods](docs/methods.md) · [Citation](CITATION.cff)
