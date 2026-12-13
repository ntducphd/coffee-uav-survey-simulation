# UAV survey simulation for intercropped coffee

The model estimates flight time, image count and ground coverage for three one-hectare plots. A second experiment compares four ways to place 12 additional photographs when the priority area lies in one patch or four.

Code for *Flight geometry and crown-proposal coverage in smallholder coffee intercropping*.

## Run

Use Python 3.13 in a virtual environment.

~~~sh
python -m pip install -r requirements.txt
python run_workflow.py
python run_workflow.py check
python -m unittest discover -s tests
~~~

## Results

| Paper | Files in `outputs/` |
|---|---|
| Figure 1a | `fig1a_flight_plan.pdf` |
| Table 1 | `geometry.csv`, `table1.csv` |
| Figure 2 | `two_stage.csv`, `priority_summary.csv`, `fig2_simulated_tradeoffs.pdf` |

![Coverage of the plot and its priority patches under four placement rules](docs/figure2.png)

With four patches, targeting a displaced map covered more of the plot than uniform placement (83.8% versus 80.4%) but less of the intended area (79.3% versus 82.2%).

[Methods](docs/methods.md) · [Reference data](reference/) · [Citation](CITATION.cff)
