# Predict a concentration trajectory

How fast does pure A approach equilibrium? Supply the two rate constants for A ⇌ B and train the network on the kinetic balance. The analytic solution gives an independent check at every sampled time.

![Predict a concentration trajectory. Curves and samples are described below.](_static/examples/forward.svg)

At 1 s the local run predicted A = 0.36634 and B = 0.63362. The analytic values are 0.36652 and 0.63348.

## Predict a serial reaction in the playground

Press **Train** to fit A, B and C with all four rate constants held fixed. The solid lines show the current network predictions. Circles are fitted measurements; crosses are later measurements held out for comparison. Purple ticks show where the kinetic equations are sampled, including beyond the observation window.

```{raw} html
<div class="kinn-figure-links"><a href="#run-forward">Run in Python ↓</a><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=fwd&amp;algo=manual&amp;colloc=latin&amp;te=2.5">Open full playground ↗</a></div>
<div class="kinn-playground" data-preset="forward"></div>
<span id="run-forward"></span>
```

```{include} _includes/playground-export.inc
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
