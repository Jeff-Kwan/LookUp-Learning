"""Train two- or four-block TIRN models on the repository's MNIST split."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from lcl.tirn import Config, Executable, TIRN, save_executable, softmax_credit
from .io import write_report
from .step12b_learning import BATCH, Data


class AccumulatorProbe:
    """Aggregate pre-action values. Sample parameter distributions, count all actions."""

    def __init__(self):
        self.rows = {}

    def observe(self, name, values, actions):
        flat = values.ravel()
        if not len(flat):
            return
        structural = name.rsplit('.', 1)[-1] in ('acquisition', 'refinement', 'retirement')
        row = self.rows.setdefault(name, dict(observations=0, sampled=0, positive_steps=0,
                                             negative_steps=0, positive=0, zero=0,
                                             sum=0., absolute_sum=0., histogram=[0] * 16))
        stride = 1 if structural else max(1, len(flat) // 2048)
        sample = flat[row['observations'] % stride::stride]
        row['observations'] += len(flat)
        row['sampled'] += len(sample)
        row['positive_steps'] += int(np.count_nonzero(actions > 0))
        if not structural:
            row['negative_steps'] += int(np.count_nonzero(actions < 0))
        row['positive'] += int(np.count_nonzero(sample > 0))
        row['zero'] += int(np.count_nonzero(sample == 0))
        row['sum'] += float(sample.sum(dtype=np.float64))
        row['absolute_sum'] += float(np.abs(sample).sum(dtype=np.float64))
        bins = np.searchsorted(PROBE_EDGES, sample, side='right')
        row['histogram'] = (np.asarray(row['histogram']) + np.bincount(bins, minlength=16)).tolist()


PROBE_EDGES = [-4, -2, -1, -.75, -.5, -.25, -.1, 0, .1, .25, .5, .75, 1, 2, 4]


def evaluate(model, x, y, batch):
    logits = np.concatenate([model.forward(x[start:start + batch])[-1]
                             for start in range(0, len(x), batch)])
    loss, _ = softmax_credit(logits, y)
    return {'accuracy': float((logits.argmax(axis=1) == y).mean()), 'ce': float(loss.mean())}


def run(data, depths, epochs, batch, config, destination, *, constructive_head=False, probe_accumulators=False):
    dataset = data.metadata
    train = data.train.astype(np.int8) * 2 - 1
    validation = data.validation.astype(np.int8) * 2 - 1
    for depth in depths:
        path = destination / f'depth-{depth}'
        path.mkdir(parents=True, exist_ok=True)
        if (path / 'metrics.json').exists():
            raise FileExistsError(f'run already exists at {path}')
        model = TIRN(train.shape[1], 10, depth, config, constructive_head=constructive_head)
        layers = model.blocks + ([model.head] if constructive_head else [])
        history = []
        cpu_start, wall_start = process_time(), perf_counter()
        for epoch in range(1, epochs + 1):
            probe = AccumulatorProbe() if probe_accumulators else None
            totals = [dict(admitted=0, retired=0, refined=0, recycled=0, steps=0) for _ in layers]
            embedding_steps = head_steps = 0
            order = data.order(epoch)
            for start in range(0, len(order), batch):
                rows = order[start:start + batch]
                _, emb, head, events = model.step(train[rows], data.targets[rows], probe=probe)
                embedding_steps += emb
                head_steps += head
                for total, event in zip(totals, events, strict=True):
                    for key, value in event.items():
                        total[key] += value
            fit = evaluate(model, train, data.targets, batch)
            val = evaluate(model, validation, data.val_targets, batch)
            for block, layer in zip(layers, totals, strict=True):
                layer['width'] = len(block.w)
            weights = [model.embedding.w, model.head.w]
            biases = [model.embedding.b, model.head.b]
            for block in model.blocks:
                weights.extend((block.w, block.v))
                biases.extend((block.b, block.bias))
            if constructive_head:
                weights.append(model.head.v)
                biases.append(model.head.bias)
            row = dict(epoch=epoch, updates=model.updates, training=fit, validation=val,
                       layers=totals, embedding_steps=embedding_steps, head_steps=head_steps,
                       weight_slots=sum(w.size for w in weights),
                       active_weights=sum(int(np.count_nonzero(w)) for w in weights),
                       integer_biases=sum(b.size for b in biases),
                       cpu_seconds=process_time() - cpu_start, wall_seconds=perf_counter() - wall_start)
            if probe is not None:
                row["accumulators"] = {"edges": PROBE_EDGES, "groups": probe.rows}
            save_executable(model, path / 'model.npz')
            probe = validation[:64]
            np.testing.assert_array_equal(Executable.load(path / 'model.npz').scores(probe), model.forward(probe)[-1])
            history.append(row)
            write_report(path / 'metrics.json', dict(depth=depth, batch=batch, config=asdict(config),
                                                    dataset=dataset, constructive_head=constructive_head, history=history))
            print(f'TIRN {depth} blocks epoch {epoch} train {fit["accuracy"]:.4f}/{fit["ce"]:.5f} '
                  f'val {val["accuracy"]:.4f}/{val["ce"]:.5f} '
                  f'widths {[layer["width"] for layer in totals]} CPU {row["cpu_seconds"]:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-prospective', action='store_true')
    parser.add_argument('--probe-accumulators', action='store_true')
    parser.add_argument('--constructive-head', action='store_true')
    parser.add_argument('--depths', type=int, nargs='+', default=[2, 4])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--cap', type=int, default=16)
    parser.add_argument("--parameter-threshold", type=float, default=Config.parameter_threshold)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--data-dir', type=Path, default=Path('data/mnist'))
    parser.add_argument('--destination', type=Path, default=Path('artifacts/tirn-mnist'))
    args = parser.parse_args()
    if min(args.epochs, args.batch, *args.depths) < 1:
        parser.error('depths, epochs and batch must be positive')
    run(Data(args.data_dir), args.depths, args.epochs, args.batch,
        Config(hidden_dim=args.hidden_dim, cap=args.cap, parameter_threshold=args.parameter_threshold,
               dense_prospective=args.dense_prospective), args.destination,
        constructive_head=args.constructive_head, probe_accumulators=args.probe_accumulators)


if __name__ == '__main__':
    main()
