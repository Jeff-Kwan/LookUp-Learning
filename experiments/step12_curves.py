"""Render the matched Step 12 width-128 learning trajectories."""

from .step11_curves import render_series


CONDITIONS = {
    "legacy-fixed": ("LUT-3 head, fixed threshold", "#415166"),
    "legacy-lut": ("LUT-3 head, programmable LUT", "#2d71a7"),
    "dense-fixed": ("Unary head, fixed threshold", "#7f655e"),
    "dense-lut": ("Unary head, programmable LUT", "#004e4e"),
    "dense-lut-stat": ("Joint LUTs, statistical support", "#c05230"),
    "dense-activation": ("Frozen mixer, ordinary inertia", "#7252a7"),
    "dense-activation-stat": ("Frozen mixer, statistical support", "#b47b00"),
    "dense-two": ("Two programmable banks", "#2468ab"),
    "dense-two-stat": ("Two banks, statistical support", "#be4b28"),
}


if __name__ == "__main__":
    render_series("step12", CONDITIONS, description=__doc__)
