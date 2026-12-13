# Survey geometry

The model uses local coordinates in metres. Each plot covers one hectare.

| Parameter | Values |
|---|---|
| Plot | 100 × 100 m square, 200 × 50 m rectangle, or 125 × 100 m rectangle with a 50 × 50 m corner removed |
| Camera | Nadir, 4,032 × 3,024 pixels, 82.1° diagonal field of view |
| Ground sample distance | 0.8, 1.5 or 2.4 cm per pixel |
| Forward overlap | 75% or 85% |
| Side overlap | 65% or 80% |
| Heading | 0° or 90° |

Each of the 72 designs runs under four conditions. The nominal grid starts at the plot boundary. The offset grid shifts half a step along each axis. The two remaining runs move the target plane 5 m closer to or farther from the camera while keeping the exposure centres fixed.

## Flight time

For ground sample distance $g$ in metres per pixel, the footprint measures $4032g$ along the flight line and $3024g$ across it. The nominal height is $5040g/[2\tan(82.1^\circ/2)]$. For footprint length $F$ and overlap fraction $o$, the spacing is $F(1-o)$.

Let $L$ be the distance flown along $n$ strips, $C$ the length of the connectors and $d$ the forward spacing. A two-second trigger interval limits speed to $v=\min(4,d/2)$ m/s. The model allows four seconds per turn and 30 seconds per pass.

$$
T=(L+C)/v+4(n-1)+30.
$$

[geometry.csv](../reference/geometry.csv) records the fraction of the plot photographed at least once (`coverage_fraction`) and the mean number of views per point (`view_equivalents`). Table 1 uses the nominal square at 0°.

## Second pass

Six images at 2.4 cm per pixel cover the square. The second pass selects 12 of 100 positions at 0.8 cm per pixel. The priority area covers 900 m² in one 30 × 30 m patch or four 15 × 15 m patches.

| Placement | Rule |
|---|---|
| Uniform | Start nearest the centre, then maximise distance to the nearest selected position. |
| Exact map | Select the largest gain in priority coverage at each step. |
| Shifted map | Apply the same rule after moving the map 8 m along each axis. |
| Random | Sample three positions per quadrant without replacement. |

Ties in the two map-based rules favour additional plot coverage, then grid order. Both layouts use the same 32 random draws (seed `20261214`). Together with the six deterministic runs, these give 70 rows in [two_stage.csv](../reference/two_stage.csv).

For the union $U$ of the 12 fine footprints, plot coverage is $|U\cap A|/|A|$ and priority coverage is $|U\cap P|/|P|$. Here $A$ is the plot and $P$ is the true priority area. The second pass follows alternating strips. A segment of length $s$ takes $\max(s/4,2)$ seconds. Total time excludes travel between passes.

## Numerical checks

`python run_workflow.py check` compares both tables with the reference files and checks output hashes in `outputs/manifest.json`. Floating-point comparisons use absolute and relative tolerances of `1e-10`. Add `--strict` to require identical SHA-256 hashes for both CSVs.
