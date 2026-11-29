#!/usr/bin/env python3
"""neuron_extract.py — morning extraction over a neuron_capture.sh run directory.

Reads every <run>/<session>/session.jsonl (the engine's compact fingerprint) plus each
session's events.json (the judge's labels), and writes a markdown summary to stdout and to
<run>/extract-summary.md.

Inputs
  session.jsonl  one JSON record per emitted token, as cuda_neuron.zig writes it:
                 {"position", "token_id", "phase", "text", "layers": [
                    {"layer", "picks": [expert ids], "weights", "act_norm",
                     "shared_share", "router_entropy"}, ...]}
                 The last slot of picks/weights is the shared expert.
  events.json    judge labels, a list of
                 {"position": int, "token_id": int, "class": "confusion"|"epiphany"|"keyword",
                  "keyword": "optional-topic"}
                 An empty list (the harness default) means "no judged events here".
  manifest.jsonl optional; gives each session's category and keyword topic. Without it the
                 session directory name (<NN>-<category>[-<topic>]__<slug>) is parsed instead.

stdlib only: numpy/pandas are not imported, so a bare python3 works.

What is and is not derivable: this file aggregates the compact routing fingerprint
(per-layer expert picks, routing weights, activation norms, router entropy). Full hidden-state
steering vectors need the taps/ captures; see the caveat emitted at the end.
"""

import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

CLASSES = ("confusion", "epiphany", "keyword")
SESSION_RE = re.compile(r"^[0-9]+-([a-z][a-z-]*)__(.+)$")


# --------------------------------------------------------------------------- loading
def load_manifest(run_dir):
    """session dir name -> (category, keyword). Empty when the run has no manifest."""
    path = os.path.join(run_dir, "manifest.jsonl")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = row.get("session") or row.get("prompt_id")
            if name:
                out[os.path.basename(str(name))] = (row.get("category"), row.get("keyword"))
    return out


def split_category(raw):
    """'keyword-rich-coral-reef' -> ('keyword-rich', 'coral-reef'); others pass through."""
    if raw and raw.startswith("keyword-rich-"):
        return "keyword-rich", raw[len("keyword-rich-"):]
    return raw, None


def load_events(path, session):
    """Events for one session; tolerant of a bare list, {'events': [...]}, or an object map."""
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError):
        print("warning: unreadable events.json in %s" % session, file=sys.stderr)
        return []
    if isinstance(doc, dict):
        doc = doc.get("events", [])
    if not isinstance(doc, list):
        return []
    out = []
    for ev in doc:
        if not isinstance(ev, dict):
            continue
        try:
            pos = int(ev["position"]) if ev.get("position") is not None else None
        except (TypeError, ValueError):
            pos = None
        try:
            tok = int(ev["token_id"]) if ev.get("token_id") is not None else None
        except (TypeError, ValueError):
            tok = None
        if pos is None and tok is None:
            continue
        cls = str(ev.get("class", ev.get("event_class", ""))).strip().lower()
        if cls not in CLASSES:
            continue
        kw = ev.get("keyword")
        out.append((pos, tok, cls, str(kw) if kw else None))
    return out


def iter_layers(record):
    """(layer_index, {picks, act_norm, shared_share, router_entropy}) from one record."""
    layers = record.get("layers")
    if not isinstance(layers, list):
        return
    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            continue
        num = layer.get("layer", idx)
        if not isinstance(num, int):
            try:
                num = int(num)
            except (TypeError, ValueError):
                num = idx
        yield num, layer


def as_floats(values):
    out = []
    for v in values or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


class Stats:
    """Accumulator for one (class, layer): scalar means/SDs and per-slot norm sums."""

    __slots__ = ("entropy", "shared", "norm_sum", "norm_n")

    def __init__(self):
        self.entropy = []
        self.shared = []
        self.norm_sum = []
        self.norm_n = 0

    def add(self, layer):
        try:
            self.entropy.append(float(layer.get("router_entropy", 0.0)))
        except (TypeError, ValueError):
            self.entropy.append(0.0)
        try:
            self.shared.append(float(layer.get("shared_share", 0.0)))
        except (TypeError, ValueError):
            self.shared.append(0.0)
        norms = as_floats(layer.get("act_norm"))
        if len(self.norm_sum) < len(norms):
            self.norm_sum.extend([0.0] * (len(norms) - len(self.norm_sum)))
        for i, v in enumerate(norms):
            self.norm_sum[i] += v
        self.norm_n += 1

    def norm_mean(self):
        if not self.norm_n:
            return []
        return [s / self.norm_n for s in self.norm_sum]


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(v, digits=3):
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    if f != f:  # NaN
        return "-"
    return ("%." + str(digits) + "f") % f


def delta(a, b):
    return a - b if (a == a and b == b) else float("nan")


# --------------------------------------------------------------------------- analysis
def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("run_dir", help="a run directory written by neuron_capture.sh")
    ap.add_argument("--top-experts", type=int, default=5, help="experts per layer per keyword (default 5)")
    ap.add_argument("--min-support", type=int, default=2, help="minimum event occurrences (default 2)")
    args = ap.parse_args(argv)

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print("error: not a directory: %s" % run_dir, file=sys.stderr)
        return 2

    manifest = load_manifest(run_dir)
    sessions = sorted(
        d for d in os.listdir(run_dir)
        if os.path.isdir(os.path.join(run_dir, d))
        and os.path.isfile(os.path.join(run_dir, d, "session.jsonl"))
    )
    if not sessions:
        print("error: no <session>/session.jsonl under %s" % run_dir, file=sys.stderr)
        return 2

    # class -> layer -> Stats ; keyword class -> layer -> Counter(expert -> hits) + totals
    stats = {c: defaultdict(Stats) for c in CLASSES}
    base = defaultdict(Stats)
    expert_hits = defaultdict(lambda: defaultdict(Counter))
    expert_slots = defaultdict(lambda: defaultdict(int))
    base_hits = defaultdict(Counter)
    base_slots = defaultdict(int)

    n_records = 0
    n_event_tokens = 0
    class_tokens = Counter()
    kw_tokens = Counter()
    kw_sessions = defaultdict(set)
    phase_tokens = Counter()
    sessions_with_events = 0
    taps_present = 0
    missing_events = 0

    for session in sessions:
        sdir = os.path.join(run_dir, session)
        m = SESSION_RE.match(session)
        category, kw_default = split_category(m.group(1) if m else None) if m else (None, None)
        if session in manifest and manifest[session][0]:
            category, kw_from_manifest = split_category(manifest[session][0])
            kw_default = kw_from_manifest or kw_default
        kw_manifest = manifest.get(session, (None, None))[1]
        kw_default = kw_manifest or kw_default

        taps_dir = os.path.join(sdir, "taps")
        if os.path.isdir(taps_dir) and os.listdir(taps_dir):
            taps_present += 1

        events_path = os.path.join(sdir, "events.json")
        if not os.path.isfile(events_path):
            missing_events += 1
        events = load_events(events_path, session)
        if events:
            sessions_with_events += 1
        event_at, event_by_token, seen = {}, {}, set()
        for pos, tok, cls, kw in events:
            label = (cls, kw or kw_default or category or cls)
            if pos is not None:
                event_at[pos] = label
            if tok is not None:
                event_by_token[tok] = label
            key = (pos, tok)
            if key in seen:
                continue
            seen.add(key)
            n_event_tokens += 1
            class_tokens[label[0]] += 1
            if label[0] == "keyword":
                kw_tokens[label[1]] += 1
                kw_sessions[label[1]].add(session)

        with open(os.path.join(sdir, "session.jsonl"), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                try:
                    pos = int(rec.get("position"))
                except (TypeError, ValueError):
                    continue
                n_records += 1
                phase_tokens[str(rec.get("phase", "?"))] += 1
                label = event_at.get(pos)
                if label is None:
                    try:
                        label = event_by_token.get(int(rec.get("token_id")))
                    except (TypeError, ValueError):
                        label = None
                for layer_num, layer in iter_layers(rec):
                    picks = layer.get("picks") or []
                    if not isinstance(picks, list):
                        picks = []
                    if label is None:
                        base[layer_num].add(layer)
                        base_slots[layer_num] += len(picks)
                        for e in picks:
                            base_hits[layer_num][e] += 1
                        continue
                    cls, kw = label
                    stats[cls][layer_num].add(layer)
                    if cls == "keyword":
                        expert_slots[kw][layer_num] += len(picks)
                        for e in picks:
                            expert_hits[kw][layer_num][e] += 1

    layers = sorted(set(base) | {l for c in CLASSES for l in stats[c]})
    out = []
    w = out.append

    w("# Neuron capture extraction")
    w("")
    w("- run: `%s`" % run_dir)
    w("- sessions with a session.jsonl: %d (with judged events: %d, without events.json: %d, with taps: %d)"
      % (len(sessions), sessions_with_events, missing_events, taps_present))
    w("- token records: %d; judged event tokens: %d" % (n_records, n_event_tokens))
    if phase_tokens:
        w("- tokens by phase: " + ", ".join("%s=%d" % kv for kv in sorted(phase_tokens.items())))
    if class_tokens:
        w("- event tokens by class: " + ", ".join("%s=%d" % kv for kv in sorted(class_tokens.items())))
    if kw_tokens:
        w("- keyword-class tokens: " + ", ".join("%s=%d" % kv for kv in sorted(kw_tokens.items())))
    if not n_event_tokens:
        w("")
        w("**No judged events.** Every token is baseline; sections 1 and 2 have nothing to compare.")
        w("Fill each session's `events.json` and re-run.")
    w("")

    w("## 1. Judged classes versus baseline")
    w("")
    w("Baseline is every token with no judged label. `H` is router entropy (nats), `shared` the shared")
    w("expert's share of routing, `Δnorm[k]` the per-slot activation-norm mean at event tokens minus")
    w("baseline. Slot order follows the router's pick order; the last slot is the shared expert.")
    w("")
    for cls in CLASSES:
        if not stats[cls]:
            w("### %s — no judged tokens" % cls)
            w("")
            continue
        w("### %s" % cls)
        w("")
        w("| layer | n ev | n base | H ev | H sd ev | H base | H sd base | ΔH | shared ev | shared base | Δshared |")
        w("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for l in layers:
            ev = stats[cls].get(l)
            bs = base.get(l)
            if ev is None or bs is None:
                continue
            w("| %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                l, len(ev.entropy), len(bs.entropy),
                fmt(mean(ev.entropy)), fmt(sd(ev.entropy)),
                fmt(mean(bs.entropy)), fmt(sd(bs.entropy)),
                fmt(delta(mean(ev.entropy), mean(bs.entropy))),
                fmt(mean(ev.shared)), fmt(mean(bs.shared)),
                fmt(delta(mean(ev.shared), mean(bs.shared))),
            ))
        w("")
        slots = max((len(v.norm_mean()) for v in stats[cls].values()), default=0)
        if slots:
            w("Per-slot activation-norm delta (event − baseline):")
            w("")
            w("| layer | " + " | ".join("s%d" % i for i in range(slots)) + " |")
            w("| ---: | " + " | ".join("---:" for _ in range(slots)) + " |")
            for l in layers:
                ev = stats[cls].get(l)
                bs = base.get(l)
                if ev is None or bs is None:
                    continue
                e, b = ev.norm_mean(), bs.norm_mean()
                cells = []
                for i in range(slots):
                    cells.append(fmt(delta(e[i] if i < len(e) else float("nan"),
                                           b[i] if i < len(b) else float("nan"))))
                w("| %d | %s |" % (l, " | ".join(cells)))
            w("")

    w("## 2. Keyword classes: over-represented experts")
    w("")
    w("Per layer, experts whose share of the keyword class's picks exceeds their baseline share.")
    w("`ratio` is (class rate / baseline rate), smoothed; `support` is the raw hit count in the class.")
    w("This is the routing-steering candidate list: bias these experts up for these keywords.")
    w("")
    if not kw_tokens:
        w("_No keyword-class events._")
        w("")
    steer = []
    for kw in sorted(kw_tokens, key=lambda k: (-kw_tokens[k], k)):
        w("### %s" % kw)
        w("")
        w("tokens=%d across %d session(s)" % (kw_tokens[kw], len(kw_sessions[kw])))
        w("")
        w("| layer | expert | ratio | support | class rate | baseline rate |")
        w("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for l in layers:
            hits = expert_hits[kw].get(l)
            if not hits:
                continue
            n_cls = expert_slots[kw].get(l, 0)
            n_base = base_slots.get(l, 0)
            if not n_cls or not n_base:
                continue
            eps = 0.5
            rows = []
            for expert, count in hits.items():
                if count < args.min_support:
                    continue
                cls_rate = count / n_cls
                base_rate = base_hits[l].get(expert, 0) / n_base
                ratio = (cls_rate + eps / n_cls) / (base_rate + eps / n_base)
                rows.append((ratio, count, expert, cls_rate, base_rate))
            rows.sort(reverse=True)
            for ratio, count, expert, cls_rate, base_rate in rows[:args.top_experts]:
                w("| %d | %d | %s | %d | %s | %s |" % (
                    l, expert, fmt(ratio), count, fmt(cls_rate, 4), fmt(base_rate, 4)))
                steer.append((kw, l, expert, ratio, count))
        w("")
    if steer:
        steer.sort(key=lambda t: -t[3])
        w("Candidate routing-steering directions (top by ratio):")
        w("")
        for kw, l, expert, ratio, count in steer[:15]:
            w("- `%s` → expert %d at layer %d (ratio %s, support %d)" % (kw, expert, l, fmt(ratio), count))
        w("")

    w("## 3. Caveat")
    w("")
    w("Everything above is derived from the compact routing fingerprint alone: expert picks,")
    w("routing weights, per-slot activation norms and router entropy per token. That supports")
    w("routing-steering directions (which experts to bias for which keyword) and statistical")
    w("differences by judged class.")
    w("")
    w("It does not support hidden-state steering vectors. Those are activation-space directions and")
    w("require the full taps/ captures (the stage-3 toggle) at the flagged layers; they are not")
    w("recoverable from the compact fingerprint. Sessions whose `taps/` is empty contribute no")
    w("activation vectors, only the derived statistics above.")
    w("")

    text = "\n".join(out) + "\n"
    sys.stdout.write(text)
    dest = os.path.join(run_dir, "extract-summary.md")
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("[extract] wrote %s" % dest, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
