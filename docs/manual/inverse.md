# Recover two rate constants

Can the measured concentrations recover both rates of A ⇌ B? The synthetic measurements were generated with rates of 2 and 1 per second. Start the fit at 1.5 and 0.7 and let it estimate both rates alongside the trajectory.

![Recover two rate constants. Curves and samples are described below.](_static/examples/inverse.svg)

The fitted forward and reverse rate constants were 1.9900 and 0.9918 per second. Compare these with the generating values of 2 and 1.

## Change the experiment in the playground

Press **Train** to estimate the four directional rate constants together with the concentration curves. Compare the solid predictions with the measured circles and the dashed synthetic reference. Crosses mark held-out measurements. The loss plot below tracks training progress by epoch.

```{raw} html
<div class="kinn-figure-links"><a href="#run-inverse">Run in Python ↓</a><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=inv&amp;algo=mle&amp;colloc=latin">Open full playground ↗</a></div>
<div class="kinn-playground" data-preset="inverse"></div>
<span id="run-inverse"></span>
```

```{include} _includes/playground-export.inc
```


## Run the A ⇌ B example

Install the release with `python -m pip install kinnlib==1.0`. From an empty working directory, run:

```sh
kinn example --kind homogeneous --mode inverse --method fixed --output inverse.json
kinn validate inverse.json
kinn run inverse.json --output inverse-result.json
```

## Train with Python

```python
import json
from pathlib import Path

from kinn import solve

problem = json.loads(Path("inverse.json").read_text())
result = solve(problem)
Path("inverse-result.json").write_text(json.dumps(result, indent=2))
print(result["status"], result["rate_constants"])
print(result["species"], result["predictions"][0]["states"][-1])
```

This example converged locally with kinnlib 1.0 on CPU. The downloadable files contain the inputs and full output used for this figure.

{download}`Example input <_static/examples/inverse.json>` · {download}`Local run output <_static/examples/inverse-result.json>`

