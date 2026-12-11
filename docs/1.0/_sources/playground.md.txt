# Forward and inverse playgrounds

Use the same A ⇌ B ⇌ C experiment to predict concentrations or estimate rates.

```{raw} html
<nav class="kinn-mode-links" aria-label="Choose a playground">
<a href="#forward">Forward</a><a href="#inverse">Inverse</a>
</nav>
```

(forward)=
## Forward: predict concentrations

Press **Train** to fit A, B and C with all four rate constants held fixed. The solid lines show the current network predictions. Circles are fitted measurements; crosses are later measurements held out for comparison. Purple ticks show where the kinetic equations are sampled, including beyond the observation window.

```{raw} html
<div class="kinn-figure-links"><a href="#run-forward">Run in Python ↓</a><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=fwd&amp;algo=manual&amp;colloc=latin&amp;te=2.5">Open full playground ↗</a></div>
<div class="kinn-playground" data-preset="forward"></div>
<span id="run-forward"></span>
```

```{include} _includes/playground-export.inc
```


(inverse)=
## Inverse: estimate rate constants

Press **Train** to estimate the four directional rate constants together with the concentration curves. Compare the solid predictions with the measured circles and the dashed synthetic reference. Crosses mark held-out measurements. The loss plot below tracks training progress by epoch.

```{raw} html
<div class="kinn-figure-links"><a href="#run-inverse">Run in Python ↓</a><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=inv&amp;algo=mle&amp;colloc=latin">Open full playground ↗</a></div>
<div class="kinn-playground" data-preset="inverse"></div>
<span id="run-inverse"></span>
```

```{include} _includes/playground-export.inc
```

