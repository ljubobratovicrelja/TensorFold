# Neuron Activation Explorer

A dependency-free browser front-end for one capture of the engine's `cuda_neuron`
telemetry: per emitted token, 40 layers of MoE router state (picks, weights,
activation norms, shared-expert share, router entropy).

No build step, no CDN, no network. Three static files plus a tiny stdlib server.

```
tools/neuron_ui/
├── index.html    # shell + inline layout
├── styles.css
├── app.js        # data load, state, fingerprint view, word/mean view
├── serve.py      # stdlib static server that also serves /dataset.json
└── README.md
```

## Run it

```sh
python3 tools/neuron_ui/serve.py            # http://127.0.0.1:8787/index.html
python3 tools/neuron_ui/serve.py --open     # ...and open a browser
```

`serve.py` serves this folder and answers `GET /dataset.json` by streaming the
capture from, in order of precedence:

1. `--data /path/to/dataset.json`
2. default `$XDG_DATA_HOME/tensorfold/neuron-ui/dataset.json`
   (i.e. `~/.local/share/tensorfold/neuron-ui/dataset.json`)

So against the standard capture location it just works:

```sh
python3 tools/neuron_ui/serve.py --data ~/.local/share/tensorfold/neuron-ui/dataset.json
```

Any other static server works too — copy or symlink the dataset next to
`index.html` as `dataset.json`, or start the server in its directory.

### Opening from `file://`

Double-clicking `index.html` works in Firefox (same-folder XHR is allowed) and
in Chrome only if launched with `--allow-file-access-from-files`. Otherwise the
tool shows its "dataset not loaded" panel; **Load dataset…** picks the JSON via
the OS file dialog, which always works. Prefer `serve.py` for day-to-day use.

## Data contract

`dataset.json` is either an array of runs, or an object `{ runs, arms?, prompts? }`
where `arms`/`prompts` optionally label each run (used by the Response-profile view).
Each run is an array of per-token records:

```jsonc
{ "runs": [
    [ { "position": 50, "token_id": 579, "phase": "PRE_THINK", "text": " the",
        "layers": [ { "layer": 0, "picks": [41,109,...], "weights": [0.19,...],
                      "act_norm": [1.01,...], "shared_share": 0.10,
                      "router_entropy": 2.02 }, ... 40 layers ] }, ... records ],
    ... more runs
  ],
  "arms": ["logic", "knowledge", ...],
  "prompts": ["17 sheep", "Atacama", ...]
}
```

Records are sorted by `position` on load. Missing layers are tolerated. The
global layer count, and the colour scales for weight / activation / entropy /
shared-share, are computed once from the whole file so every run and every
selection shares one axis.

## Using it

**Left — activation fingerprint.** Rows are layers 0…39 top to bottom (fixed
axis, so it reads the same for any token). Columns: router entropy, shared
expert share, then the 9 expert slots — the 8 routed experts sorted by weight
plus the shared expert emitted last. Hover any cell for exact numbers; `color`
switches the heatmap between router weight, activation norm and expert id.

**Right — emitted text.** One clickable span per record; concatenates to the
reply. *Chips* (default) makes whitespace tokens visible (`␣`, `⏎`); *prose*
renders the continuous text. `←`/`→` step token by token, `Home`/`End` jump.
Phase legend at the top both colours and filters the stream.

**Words tab.** Distinct token strings with frequency bars, grouped by
*trimmed token* (default), *exact token* or *lowercase*. Clicking a word selects
**all** of its instances in the run: members are underlined in the text pane and
the left pane switches from single-token to the **mean activation over those
instances**, with `±1σ` whiskers on the entropy and shared-share bars and a
white `mean ± σ` marker inside each weight cell. Click the row again (or any
token in the text) to return to single-token mode.

The URL hash keeps `run`/`pos`/`mode`/`key`/`g`, so a selection is linkable.

**Response profile view.** A whole-response (not per-token) histogram: one bar per
expert (0–256, `S` = the shared expert), height = mean router mass per token. In
**Compare arms** mode it overlays the means of two arms (e.g. `logic` vs `knowledge`,
from the optional `arms` label) side-by-side per expert, with ±σ in tooltips; in
**current run** mode it shows the active run alone. Controls: a **layer** selector
(`all layers` or one named layer), an arm/run mode switch, a usage/separation sort,
and **`norm shared`** — the shared expert fires on *every* token, so unchecked it
dominates the scale (~30× a routed expert); checked scales it to a routed expert's
pick rate. A strip below the histogram plots per-layer arm separation (1 − cosine of
the two arms' usage vectors), marking the layer that separates them most. Layers are
named `gdn·<group>` / `attn·<group>` (qwen3.6-35B-A3B: index `%4==3` is gated
attention, the other three are Gated DeltaNet), and ★ marks attention layers in the
fingerprint axis.

## Extension point

Everything the UI knows lives in one serialisable object:
`NeuronUI.state` (`mode`, `selectedPos`, `groupKey`, `colorBy`, `view`,
`grouper`, `rightTab`, …). Views and grouping strategies are registries:

```js
// a new left-pane view, rendered whenever selection/state changes
NeuronUI.registerView('layer-lines', {
  label: 'Layer lines',
  render(host, ctx) {
    // ctx = { selection, stats, state, run }
    // ctx.stats = { n, layers: [{ entropy:{m,s}, share:{m,s},
    //               weights:[{m,s,expert}], act:[{m,s}] }] }
    host.innerHTML = '';
    // ...draw whatever you like; SVG helpers live in app.js
  },
});

// a new bucket key for the Words view + mean aggregation
NeuronUI.registerGrouper('stem', { label: 'stem', key: (t) => t.trim().toLowerCase().slice(0, 4) });

// elsewhere
NeuronUI.setState({ view: 'layer-lines' });
```

`registerView`/`registerGrouper` may be called from a script tag after
`app.js` (e.g. `index.html?view=layer-lines`); the registration list, the
legend, the run selector and the token stream all follow `state`.

## Verification

```sh
node --check tools/neuron_ui/app.js
# headless render + interaction self-test, served:
python3 tools/neuron_ui/serve.py --port 8787 &
chromium --headless --virtual-time-budget=30000 --dump-dom \
  'http://127.0.0.1:8787/index.html?selftest=1' | grep -o 'selftest: [A-Z]*'
```

`?selftest=1` asserts the dataset shape, that 360 heatmap cells are drawn, that
a group selection covers every instance, that mean±std is non-degenerate and
that members are highlighted. Its result is a JSON blob in `<pre id="selftest">`
and a `selftest: PASS|FAIL` banner.

## Known limitations

- **Grouping is by token piece, not by word.** The capture stores BPE-style
  pieces (`" the"`, `" under"`, `"stand"`). The *trimmed token* grouper merges
  leading/trailing whitespace variants but cannot merge `"under"` + `"stand"`;
  no tokenizer or offset map ships with the data, so multi-piece words are not
  reassembled. Raise it upstream (token offsets in the capture) if that matters.
- **Slots are rank-aligned, not expert-aligned.** Column *j* is the j-th
  heaviest routed expert for that token, not a fixed expert id. The mean is
  therefore over "the 3rd choice", not over "expert 217"; the *expert* colour
  channel shows which ids actually appear, and the tooltip names the modal id.
- Slot 9 is the shared expert (constant id in this capture), appended after the
  top-8 with its own weight scale — don't compare its colour to slots 1–8. Because
  it fires on every token it dominates any summed histogram; use the profile view's
  `norm shared` toggle to compare it against routed experts.
- **Expert ids are per-layer.** The same id at different layers is a different FFN,
  so an "all layers" histogram sums unrelated computation. Prefer a single named
  layer for interpreting expert ids; the response-profile view's layer selector is
  the place to do that. The per-layer separation strip respects this by keeping the
  layer axis fixed.
- `σ` is the population standard deviation over the selected instances, so a
  group of one shows a zero-width band by construction.
- This capture's records are all `PRE_THINK`; the legend is built for all three
  phases but only the one present will have a non-zero count.
- The run selector reads whatever runs the file has; nothing is hardcoded to
  three. Loaded files live only in the page; nothing is persisted or uploaded.
