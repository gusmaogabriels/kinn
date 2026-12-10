# Predict a concentration trajectory

How fast does pure A approach equilibrium? Supply the two rate constants for A ⇌ B and train the network on the kinetic balance. The analytic solution gives an independent check at every sampled time.

![Predict a concentration trajectory. Curves and samples are described below.](_static/examples/forward.svg)

At 1 s the local run predicted A = 0.36634 and B = 0.63362. The analytic values are 0.36652 and 0.63348.

## Predict a serial reaction in the playground

Press **Train** in **Forward · Data**. The four rates stay fixed while the network fits the early concentration measurements (circles). Look to the right of the observation window: the faded crosses are future sample measurements withheld from the fit. Compare each cross with the curve of the same color. The purple ticks show where the model checks the kinetic equations, including in the future.

```{include} _includes/playground-export.inc
```

```{raw} html
<div class="kinn-playground" data-preset="forward"></div>
<p><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=fwd&amp;algo=manual&amp;colloc=latin&amp;te=2.5">Open the full-page forward playground</a></p>
```


## Run the A ⇌ B example

Install the release with `python -m pip install kinnlib==1.0`. From an empty working directory, run:

```sh
kinn example --kind homogeneous --mode forward --method fixed --output forward.json
kinn validate forward.json
kinn run forward.json --output forward-result.json
```

## Train with Python

```python
import json
from pathlib import Path

from kinn import solve

problem = json.loads(Path("forward.json").read_text())
result = solve(problem)
Path("forward-result.json").write_text(json.dumps(result, indent=2))
print(result["status"], result["rate_constants"])
print(result["species"], result["predictions"][0]["states"][-1])
```

This example converged locally with kinnlib 1.0 on CPU. The downloadable files contain the inputs and full output used for this figure.

{download}`Example input <_static/examples/forward.json>` · {download}`Local run output <_static/examples/forward-result.json>`
