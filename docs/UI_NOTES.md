# UI and chart conventions

## Palette

Series colour is assigned per **strategy**, in fixed slot order, in
`app/_shared.py`:

| Slot | Strategy | Hex |
| :--- | :--- | :--- |
| 1 | `random` | `#2a78d6` |
| 2 | `optuna` | `#eb6834` |
| 3 | `gemini` | `#1baf7a` |
| 4 | `hybrid` | `#eda100` |

The mapping is a constant, not derived from whatever is being plotted, so
hiding a strategy in the filter never repaints the ones left on screen.

This set was validated against the pinned light surface (`#fcfcfb`): the
lightness band, chroma floor, colour-vision-deficiency separation
(worst adjacent pair ΔE 9.1) and normal-vision floor (worst adjacent ΔE 22.9)
all pass. Two slots (aqua, yellow) sit below 3:1 contrast against the surface,
so **identity never rests on colour alone**: every convergence line carries a
direct end-label as well as a legend entry, and every chart has a table view
under it.

## Why the theme is pinned

`.streamlit/config.toml` pins the light theme. A dark theme is not an automatic
inversion — the series steps have to be re-chosen for the dark surface and
re-validated as a set. Until someone does that, pinning is the honest option.

## Chart rules in use

* **One y-axis, ever.** Two measures on different scales get two charts.
* Convergence is a step-line (`shape="hv"`): best-so-far only changes when a
  trial beats the incumbent, and a straight interpolation would imply progress
  between trials that did not happen.
* 2px lines, 8px markers with a 2px surface ring, recessive grid, no gridlines
  on the trial axis.
* Failed trials are drawn as grey ×, not dropped — a strategy that crashes a
  third of its budget should look bad.
* Hover is on by default; legend sits above the plot; filters sit in one row
  above the charts.
* Every chart has a `st.dataframe` table view and a CSV download beneath it.
