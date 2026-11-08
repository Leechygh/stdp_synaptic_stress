"""MNIST/N-MNIST hardware-aware STDP lifetime campaigns with independent trainings.

Every cycle starts from a fresh SNN: healthy weights, adaptation and transient
state are reinitialized. Only physical wear and permanent stuck faults persist.
Each cycle trains once and rebuilds its readout before evaluation. Reinitialization
programming is not included in the STDP wear counters.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .model import LocalDiehlAndCookConductanceSJ, DiehlAndCookConductanceSJ
from . import core
from .remap_policy import effective_remap_method
from .history import resume_history
from .data import balanced_indices, cycle_classes


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("mnist", "nmnist", "kmnist"), default="mnist")
    p.add_argument("--classes-per-cycle", type=int, choices=(5, 10), default=10)
    p.add_argument("--class-policy", choices=("per-cycle", "fixed"), default="per-cycle")
    p.add_argument("--event-start-ms", type=int, default=0)
    p.add_argument("--polarity", choices=("on", "off", "merged"), default="merged")
    p.add_argument("--data-dir", type=Path, default=Path("datasets"))
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--resume", nargs="?", const="__OUTPUT_DIR__", metavar="RUN_DIR",
                   help="Continue an existing life-cycle campaign; omit RUN_DIR to use --output-dir. "
                        "Saved settings are inherited; --epochs is the total target, not extra cycles")
    p.add_argument("--epochs", "--rounds", type=int, default=10,
                   help="Total independent train/assign/test cycles, with a full SNN reset before each training")
    p.add_argument("--stop-on-failure", action=argparse.BooleanOptionalAction, default=False,
                   help="Stop after evaluating and saving the first cycle with failed synapses; "
                        "--epochs remains the maximum total cycle count")
    p.add_argument("--train-limit", type=int, default=5000)
    p.add_argument("--train-only", action="store_true",
                   help="Save training, weights and stress diagnostics without assignment or evaluation")
    p.add_argument("--assign-limit", type=int, default=5000)
    p.add_argument("--test-limit", type=int, default=5000)
    p.add_argument("--architecture", choices=("local", "diehl_cook"), default="local",
                   help="Local receptive fields or fully connected Diehl and Cook")
    p.add_argument("--n-hidden", type=int, default=400,
                   help="Hidden neurons for diehl_cook (default: 400)")
    p.add_argument("--crop-size", type=int, default=20)
    p.add_argument("--kernel-size", type=int, default=12)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--n-filters", type=int, default=25)
    p.add_argument("--time-steps", type=int, default=250)
    p.add_argument("--max-rate-hz", type=float, default=60.0)
    p.add_argument("--w-min", type=float, default=0.01)
    p.add_argument("--nu-pre", type=float, default=1e-4)
    p.add_argument("--nu-post", type=float, default=1e-2)
    p.add_argument("--theta-plus", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=100.0)
    p.add_argument("--tau-theta", type=float, default=1e7)
    p.add_argument("--tau-trace", type=float, default=20.0)
    p.add_argument("--exc-threshold", type=float, default=-52.0)
    p.add_argument("--inh-threshold", type=float, default=-40.0)
    p.add_argument("--exc", type=float, default=22.5)
    p.add_argument("--local-inhibition", type=float, default=17.5)
    p.add_argument("--theta-scale", type=float, default=0.25)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--significant-update-threshold", type=float, default=0.01)
    p.add_argument("--failure-mode", choices=("none", "lrs", "hrs", "mrs"), default="lrs")
    p.add_argument("--failure-after-updates", type=int, default=1000)
    p.add_argument("--remap-method", choices=("no_remap", "random", "spread_stress", "spread_until_failure"), default="no_remap")
    p.add_argument("--stress-save-every", type=int, default=0)
    p.add_argument("--max-plotted-neurons", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    tokens = list(sys.argv[1:] if argv is None else argv)
    preliminary = p.parse_args(tokens)
    saved = None
    if preliminary.resume is not None:
        resume_root = (preliminary.output_dir if preliminary.resume == "__OUTPUT_DIR__"
                       else Path(preliminary.resume))
        if resume_root is None:
            p.error("Use --resume RUN_DIR or --resume --output-dir RUN_DIR")
        resume_root = resume_root.resolve()
        if preliminary.output_dir is not None and preliminary.output_dir.resolve() != resume_root:
            p.error("--output-dir must match the campaign being resumed")
        try:
            saved = json.loads((resume_root / "config.json").read_text())
        except (OSError, ValueError) as error:
            p.error(f"Cannot read resume configuration: {error}")
        # Older checkpoints are unambiguously local; protect against changing
        # architecture when resuming a pre-architecture configuration.
        saved.setdefault("architecture", "local")
        saved.setdefault("n_hidden", 400)
        if saved.get("full_snn_reset_between_cycles") is not True:
            p.error("This is not an independent-training life-cycle campaign. "
                    "Continuous-learning runs cannot be resumed as the same experiment")
        # Inherit CLI settings only, excluding control fields from previous invocations.
        defaults = {a.dest: saved[a.dest] for a in p._actions
                    if a.dest in saved and a.dest not in ("help", "resume", "output_dir")}
        p.set_defaults(**defaults)
        args = p.parse_args(tokens)
        # Runtime/location settings may change, scientific parameters must match.
        mutable = {"resume", "output_dir", "epochs", "data_dir", "threads", "device",
                   "num_workers", "max_plotted_neurons", "stress_save_every", "stop_on_failure", "help"}
        for action in p._actions:
            name = action.dest
            if name not in mutable and name in saved and getattr(args, name) != saved[name]:
                p.error(f"Cannot change --{name.replace('_', '-')} when resuming "
                        f"(saved={saved[name]!r}, requested={getattr(args, name)!r})")
        args.output_dir = resume_root
        args.resume = str(resume_root)
    else:
        args = preliminary
    for name in ("epochs", "crop_size", "kernel_size", "stride", "n_filters", "n_hidden", "time_steps",
                 "failure_after_updates", "max_plotted_neurons", "threads"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("train_limit", "assign_limit", "test_limit"):
        value = getattr(args, name)
        if value <= 0 or value % args.classes_per_cycle:
            p.error(f"--{name.replace('_', '-')} must be positive and divisible by classes-per-cycle for exact balance")
    for name in ("tau", "tau_theta", "tau_trace", "significant_update_threshold", "max_rate_hz"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("theta_scale", "nu_pre", "nu_post", "theta_plus", "local_inhibition", "exc"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    maximum = 34 if args.dataset == "nmnist" else 28
    if args.crop_size > maximum or (args.architecture == "local" and args.kernel_size > args.crop_size):
        p.error(f"Require kernel-size <= crop-size <= {maximum}")
    if args.event_start_ms < 0:
        p.error("--event-start-ms must be nonnegative")
    if args.max_retries < 0 or args.num_workers < 0 or args.stress_save_every < 0 or args.seed < 0:
        p.error("Retries, workers, save interval and seed must be nonnegative")
    if not 0 <= args.w_min <= 1 or not math.isfinite(args.w_min):
        p.error("--w-min must lie in [0,1]")
    if args.stop_on_failure and args.failure_mode == "none":
        p.error("--stop-on-failure requires --failure-mode lrs, hrs or mrs")
    if args.output_dir is None:
        base = Path("results/hw_failure")
        if args.architecture == "diehl_cook":
            base /= "diehl_cook"
        args.output_dir = base / args.failure_mode / args.remap_method
    if args.resume is None and args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error(f"Output directory must be empty: {args.output_dir}")
    return args


@torch.no_grad()
def restore_physical_history(network, stage):
    """Restore only physical wear/failure buffers into a fresh network."""
    physical = network.connection_mask.detach().cpu().numpy()
    mask = np.load(stage / "connection_mask.npy", allow_pickle=False)
    if not np.array_equal(mask, physical):
        raise ValueError("Saved physical connectivity does not match this network")
    names = {"significant_update_counts": "cumulative_significant_updates.npy",
             "cumulative_absolute_changes": "cumulative_absolute_changes.npy",
             "failed_synapses": "failed_synapses.npy"}
    arrays = {}
    for name, filename in names.items():
        values = np.load(stage / filename, allow_pickle=False)
        target = getattr(network, name)
        if values.shape != tuple(target.shape) or not np.isfinite(values).all():
            raise ValueError(f"Invalid shape or non-finite values in {filename}")
        if (values < 0).any() or values[~physical].any():
            raise ValueError(f"Invalid physical wear values in {filename}")
        if name == "significant_update_counts" and not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Non-integer stress counts in {filename}")
        if name == "failed_synapses" and values.dtype != np.bool_:
            raise ValueError(f"Non-boolean failure mask in {filename}")
        arrays[name] = values
    metrics = json.loads((stage / "metrics.json").read_text())
    if int(arrays["significant_update_counts"].sum()) != metrics["cumulative_significant_updates"]:
        raise ValueError("Stress counts disagree with saved metrics")
    if int(arrays["failed_synapses"].sum()) != metrics["cumulative_failed_synapses"]:
        raise ValueError("Failure mask disagrees with saved metrics")
    for name, values in arrays.items():
        target = getattr(network, name)
        target.copy_(torch.as_tensor(values, dtype=target.dtype, device=target.device))
    network.enforce_failures()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def subset_loader(dataset, indices, workers):
    # Indices already have a reproducible random order, no shared RNG with Poisson.
    return DataLoader(Subset(dataset, indices.tolist()), batch_size=1, shuffle=False,
                      num_workers=workers, generator=torch.Generator().manual_seed(0))


def local_routing(network, dataset, indices, mode, seed):
    """Swap whole location groups, then permute the slots inside each field.

    Wear is always indexed by original physical synapses. Overlapping fields
    have independent routing. Active source locations go to least-worn groups.
    """
    physical = network.connected_input_indices.cpu().numpy()
    fields = physical[::network.n_filters]
    rng = np.random.default_rng(seed)
    activity = np.zeros(network.n_input, dtype=np.float64)
    if mode == "spread_stress":
        from tqdm import tqdm
        for index in tqdm(indices, desc="Estimating routing activity"):
            sample = dataset[int(index)][0].numpy()
            if sample.ndim == 3 and sample.shape[0] != 1:
                sample = sample.sum(axis=0)
            activity += sample.reshape(-1)
        activity /= len(indices)
    counts = network.significant_update_counts.cpu().numpy()
    field_wear = np.stack([
        counts[i * network.n_filters:(i+1) * network.n_filters, pixels].mean(axis=0)
        for i, pixels in enumerate(fields)
    ])
    assignment = np.arange(network.n_locations)
    if mode == "random":
        assignment = rng.permutation(network.n_locations)
    elif mode == "spread_stress":
        dest = np.argsort(field_wear.mean(axis=1), kind="stable")
        sources = np.argsort(-activity[fields].mean(axis=1), kind="stable")
        assignment[dest] = sources
    routes = fields[assignment].copy()
    for location in range(network.n_locations):
        if mode == "random":
            routes[location] = rng.permutation(routes[location])
        elif mode == "spread_stress":
            least_worn = np.argsort(field_wear[location], kind="stable")
            most_active = np.argsort(-activity[routes[location]], kind="stable")
            routes[location, least_worn] = routes[location, most_active].copy()
    return {"input_routes": routes, "field_assignment": assignment,
            "estimated_input_activity": activity, "reference_field_wear": field_wear,
            "physical_field_pixels": fields}


def fully_connected_routing(network, dataset, indices, mode, seed):
    """Permute individual physical slots independently within each post neuron.

    Every row retains each input exactly once. Counters, failures and weights
    stay on physical devices; routes alone change at fresh-training boundaries.
    Activity is an input-only proxy for future wear, as in local_routing.
    """
    if mode not in ("no_remap", "random", "spread_stress"):
        raise ValueError(f"Unknown routing mode: {mode}")
    routes = network.connected_input_indices.cpu().numpy().copy()
    wear = network.significant_update_counts.cpu().numpy().copy()
    activity = np.zeros(network.n_input, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if mode == "spread_stress":
        if len(indices) == 0:
            raise ValueError("Activity estimation requires training samples")
        from tqdm import tqdm
        for index in tqdm(indices, desc="Estimating routing activity"):
            sample = dataset[int(index)][0].numpy()
            if sample.ndim == 3 and sample.shape[0] != 1:
                sample = sample.sum(axis=0)
            activity += sample.reshape(-1)
        activity /= len(indices)
        most_active = np.argsort(-activity, kind="stable")
        for neuron in range(network.n_neurons):
            least_worn = np.argsort(wear[neuron], kind="stable")
            routes[neuron, least_worn] = most_active
    elif mode == "random":
        for neuron in range(network.n_neurons):
            routes[neuron] = rng.permutation(network.n_input)
    return {"input_routes": routes, "estimated_input_activity": activity,
            "reference_synapse_wear": wear}


def save_histogram(directory, incremental, cumulative, physical):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, values, title in zip(axes, (incremental[physical], cumulative[physical]),
                                 ("Updates this cycle", "Cumulative updates")):
        ax.hist(values, bins=50, color="#315a9e")
        ax.set(title=title, xlabel="Significant updates per physical synapse", ylabel="Synapses")
    fig.savefig(directory / "significant_update_histogram.png", dpi=180)
    plt.close(fig)


def save_summary(directory, rows):
    atomic_json(directory / "summary.json", rows)
    core.save_csv(rows, directory / "summary.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, constrained_layout=True)
    x = [r["epoch"] for r in rows]
    axes[0].plot(x, [r["accuracy"] * 100 for r in rows], "o-")
    axes[0].set(ylabel="Soft 2-gram accuracy (%)", ylim=(0, 100))
    axes[1].plot(x, [r["failed_fraction"] * 100 for r in rows], "o-", color="firebrick")
    axes[1].set(ylabel="Failed physical synapses (%)", xlabel="Training life cycle", ylim=(0, 100))
    fig.savefig(directory / "accuracy_and_failures.png", dpi=180)
    plt.close(fig)


def fresh_lifecycle_network(args, device, previous=None):
    """Create a fresh SNN while retaining only the physical device history.

    The same seed gives matched initial healthy weights across cycles and remap
    methods. Routing is recomputed afterwards from retained physical wear.
    Reset programming is excluded from the learning-update wear metric.
    """
    core.seed_everything(args.seed)
    fully_connected = getattr(args, "architecture", "local") == "diehl_cook"
    model = DiehlAndCookConductanceSJ if fully_connected else LocalDiehlAndCookConductanceSJ
    topology = ({"n_hidden": getattr(args, "n_hidden", 400)} if fully_connected else
                {"kernel_size": args.kernel_size, "stride": args.stride, "n_filters": args.n_filters})
    network = model(
        input_shape=(args.crop_size, args.crop_size), **topology, local_inh=args.local_inhibition,
        exc=args.exc, nu=(args.nu_pre, args.nu_post), w_min=args.w_min,
        theta_plus=args.theta_plus, tau=args.tau, tau_theta=args.tau_theta,
        tau_trace=args.tau_trace, exc_threshold=args.exc_threshold, inh_threshold=args.inh_threshold,
        significant_update_threshold=args.significant_update_threshold,
        failure_mode=args.failure_mode, failure_after_updates=args.failure_after_updates,
    ).to(device)
    if previous is not None:
        with torch.no_grad():
            if not torch.equal(network.connection_mask, previous.connection_mask):
                raise ValueError("Physical connectivity must remain unchanged across life cycles")
            for name in ("significant_update_counts", "cumulative_absolute_changes",
                         "failed_synapses"):
                getattr(network, name).copy_(getattr(previous, name))
            # Failed devices cannot be reprogrammed during the fresh initialization.
            failed = network.failed_synapses & network.connection_mask
            if args.failure_mode != "none":
                network.enforce_failures()
            elif bool(failed.any()):
                raise ValueError("Retained faults require an LRS, HRS or MRS failure mode")
    network.reset_state()
    return network


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    core.seed_everything(args.seed)
    device = core.choose_device(args.device)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    summary, last_stage, incomplete = resume_history(root) if args.resume else ([], None, [])
    start_epoch = int(summary[-1]["epoch"]) + 1 if summary else 1
    if args.stop_on_failure and summary and summary[-1]["cumulative_failed_synapses"] > 0:
        print(f"Cycle {start_epoch - 1} already has failures. Nothing to run with --stop-on-failure. "
              "Use --no-stop-on-failure to continue studying degradation.")
        return
    if args.epochs < start_epoch:
        raise ValueError(f"Campaign already reaches cycle {start_epoch - 1}. "
                         f"Use --epochs greater than {start_epoch - 1} to extend it")
    config = {**vars(args), "data_dir": str(args.data_dir), "output_dir": str(root),
              "model": ("DiehlAndCookConductanceSJ" if args.architecture == "diehl_cook"
                        else "LocalDiehlAndCookConductanceSJ"), "w_max": 1.0,
              "routing_granularity": "per_neuron_synapse" if args.architecture == "diehl_cook" else "local_field",
              "weight_sum_normalization": False,
              "sampling": "full splits shuffled once with natural class frequencies; smaller subsets exactly balanced without replacement",
              "train_assignment_overlap": "allowed", "adaptation_persists_across_epochs": False,
              "experiment": "independent_training_life_cycles",
              "full_snn_reset_between_cycles": True,
              "initialization_seed_each_cycle": args.seed,
              "healthy_weights_reinitialized_each_cycle": True,
              "physical_wear_and_faults_persist": True,
              "reset_programming_counted_as_stress": False,
              "stress_definition": "effective soft-bounded absolute delta weight >= threshold per simulation step, before fault jump",
              "fault_jump_counted_as_stress": False}
    train, test, class_names = core.make_datasets(args)
    if args.dataset == "nmnist":
        manifest = {"train": train.files, "test": None if test is None else test.files}
        manifest_path = root / "dataset_manifest.json"
        if args.resume:
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("N-MNIST file ordering differs from the saved dataset manifest")
    # Reject impossible sizes before doing any training.
    requested_subsets = [(train.targets, args.train_limit)]
    if not args.train_only:
        requested_subsets.extend(((train.targets, args.assign_limit), (test.targets, args.test_limit)))
    for targets, size in requested_subsets:
        for cycle in range(start_epoch, args.epochs + 1):
            balanced_indices(targets, size, np.random.default_rng(args.seed), cycle_classes(args, cycle))
    network = fresh_lifecycle_network(args, device)
    physical = network.connection_mask.cpu().numpy()
    total_epochs = args.epochs
    if last_stage is not None:
        restore_physical_history(network, last_stage)
        # Preserve interrupted output instead of overwriting it. Only the final
        # uncommitted cycle can be retrained; all completed cycles remain intact.
        for stage in incomplete:
            archive = root / "interrupted_cycles"
            archive.mkdir(exist_ok=True)
            stage.rename(archive / f"{stage.name}_{time.time_ns()}")
        print(f"Resuming after cycle {start_epoch - 1}; training cycles {start_epoch}..{total_epochs}. "
              "Only physical wear and failures are restored; the SNN is reinitialized.")
    if args.dataset == "nmnist" and not args.resume:
        atomic_json(manifest_path, manifest)
    atomic_json(root / "config.json", config)
    print(f"Device {device}, threads {args.threads}, {network.n_neurons} neurons, "
          f"{network.n_physical_synapses:,} physical synapses. "
          f"Failures {args.failure_mode} after {args.failure_after_updates} significant updates.")
    for epoch in range(start_epoch, total_epochs + 1):
        stage = root / f"{epoch:02d}_{args.dataset}"
        stage.mkdir()
        start_time = time.perf_counter()
        if epoch > 1:
            network = fresh_lifecycle_network(args, device, previous=network)
        # Log the actual pre-training state separately from the end-of-cycle state.
        initial_weights = network.input_exc.weight.detach()[network.connection_mask]
        cycle_initialization = {
            "cycle": epoch, "seed": args.seed, "full_snn_reset": True,
            "initial_theta_mean": float(network.exc_neurons.theta.mean()),
            "initial_theta_max": float(network.exc_neurons.theta.max()),
            "initial_weight_mean": float(initial_weights.mean()),
            "initial_weight_std": float(initial_weights.std()),
            "retained_significant_updates": int(network.significant_update_counts.sum()),
            "retained_failed_synapses": int(network.failed_synapses[network.connection_mask].sum()),
            "reset_programming_counted_as_stress": False,
        }
        (stage / "cycle_initialization.json").write_text(json.dumps(cycle_initialization, indent=2))
        # Independent named streams ensure changing assignment sizes cannot alter training draws.
        streams = [np.random.default_rng(np.random.SeedSequence([args.seed, epoch, stream]))
                   for stream in range(3)]
        selected_classes = cycle_classes(args, epoch)
        args.label_map = {int(label): i for i, label in enumerate(selected_classes)}
        class_names = [str(label) for label in selected_classes]
        atomic_json(stage / "classes.json", {"original_labels": selected_classes.tolist(),
                    "readout_labels": list(range(len(selected_classes)))})
        train_ids = balanced_indices(train.targets, args.train_limit, streams[0], selected_classes)
        sampled_splits = [("train", train_ids)]
        if not args.train_only:
            assign_ids = balanced_indices(train.targets, args.assign_limit, streams[1], selected_classes)
            test_ids = balanced_indices(test.targets, args.test_limit, streams[2], selected_classes)
            sampled_splits.extend((("assign", assign_ids), ("test", test_ids)))
        for name, ids in sampled_splits:
            np.save(stage / f"{name}_indices.npy", ids)
        # First epoch identity for matched initialization across remapping strategies.
        failed_at_start = int(network.failed_synapses[network.connection_mask].sum())
        effective_method = effective_remap_method(args.remap_method, epoch, failed_at_start)
        print(f"[ROUTING] cycle {epoch}: strategy={args.remap_method}, "
              f"effective={effective_method}, retained failures={failed_at_start}")
        atomic_json(stage / "remap_policy.json", {
            "strategy": args.remap_method, "effective_method": effective_method,
            "failed_at_start": failed_at_start,
            "remapping_stopped": args.remap_method == "spread_until_failure" and failed_at_start > 0,
        })
        route_fn = fully_connected_routing if args.architecture == "diehl_cook" else local_routing
        routing = route_fn(network, train, train_ids, effective_method, args.seed + epoch)
        network.set_input_routes(routing["input_routes"])
        for name, array in routing.items():
            np.save(stage / f"{name}.npy", array)
        loaders = [subset_loader(train, train_ids, args.num_workers)]
        if not args.train_only:
            loaders.extend((subset_loader(train, assign_ids, args.num_workers),
                            subset_loader(test, test_ids, args.num_workers)))
        start_counts = network.significant_update_counts.cpu().numpy().copy()
        start_failed = network.failed_synapses.cpu().numpy().copy()
        start_abs = float(network.cumulative_absolute_changes.sum())
        args.output_dir, args.epochs = stage, 1
        # Isolate training Poisson streams from previous assignment/test sizes and retries.
        core.seed_everything(args.seed + epoch * 3)
        if args.train_only:
            print(f"Life cycle {epoch}/{total_epochs}, training samples {len(train_ids)} (training only)")
        else:
            print(f"Life cycle {epoch}/{total_epochs}, train/assign/test "
                  f"{len(train_ids)}/{len(assign_ids)}/{len(test_ids)}")
        train_start = time.perf_counter()
        history = core.train_unsupervised(network, loaders[0], args, device)
        training_seconds = time.perf_counter() - train_start
        history[0]["epoch"] = epoch
        end_counts = network.significant_update_counts.cpu().numpy().copy()
        failed = network.failed_synapses.cpu().numpy().copy()
        incremental = end_counts - start_counts
        for name, array in (("cumulative_significant_updates", end_counts),
                            ("incremental_significant_updates", incremental),
                            ("failed_synapses", failed), ("connection_mask", physical)):
            np.save(stage / f"{name}.npy", array)
        np.save(stage / "cumulative_absolute_changes.npy", network.cumulative_absolute_changes.cpu().numpy())
        if args.train_only:
            row = {**history[0], "stage": epoch, "dataset": args.dataset, "train_only": True, "selected_classes": selected_classes.tolist(),
                   "accuracy": None, "evaluation_performed": False,
                   "remap_method": "identity" if epoch == 1 else effective_method,
                   "failure_mode": args.failure_mode,
                   "significant_update_threshold": args.significant_update_threshold,
                   "failure_after_updates": args.failure_after_updates,
                   "incremental_significant_updates": int(incremental[physical].sum()),
                   "incremental_mean_per_synapse": float(incremental[physical].mean()),
                   "cumulative_mean_per_synapse": float(end_counts[physical].mean()),
                   "failed_fraction": float(failed[physical].mean()),
                   "cumulative_absolute_weight_change": float(network.cumulative_absolute_changes.sum()),
                   "training_seconds": training_seconds,
                   "n_physical_plastic_synapses": network.n_physical_synapses,
                   "w_min": args.w_min, "w_max": 1.0}
            stage_config = {**config, "epoch": epoch, "output_dir": str(stage), "selected_classes": selected_classes.tolist()}
            (stage / "config.json").write_text(json.dumps(stage_config, indent=2))
            (stage / "metrics.json").write_text(json.dumps(row, indent=2))
            core.save_csv(history, stage / "training_history.csv")
            np.save(stage / "weights.npy", network.input_exc.weight.detach().cpu().numpy())
            torch.save({"model_state_dict": network.state_dict(), "epoch": epoch,
                        "stage": epoch, "dataset": args.dataset, "args": stage_config,
                        "training_metrics": row}, stage / "local_diehl_cook_conductance.pth")
            summary.append(row)
            atomic_json(root / "summary.json", summary)
            core.save_csv(summary, root / "summary.csv")
            save_histogram(stage, incremental, end_counts, physical)
            core.plot_local_maps(network, network.input_exc.weight, stage / "local_weight_heatmaps.png",
                                 "Conductance G/G_high", args.max_plotted_neurons, "hot")
            core.plot_local_maps(network, network.significant_update_counts,
                                 stage / "cumulative_stress_heatmaps.png", "Cumulative significant updates",
                                 args.max_plotted_neurons, "magma")
            core.plot_local_maps(network, torch.as_tensor(incremental),
                                 stage / "incremental_stress_heatmaps.png", "Significant updates this cycle",
                                 args.max_plotted_neurons, "magma")
            print(f"Significant updates {row['incremental_significant_updates']:,}; "
                  f"mean per synapse {row['cumulative_mean_per_synapse']:.3f}; "
                  f"max {row['max_updates_per_synapse']}; failures {row['cumulative_failed_synapses']:,}")
            if args.stop_on_failure and row["cumulative_failed_synapses"] > 0:
                print(f"Stopping after completed life cycle {epoch}: synaptic failures detected.")
                break
            continue
        original_theta = network.exc_neurons.theta.detach().clone()
        theta_stats = {"scale": args.theta_scale, "original_min": float(original_theta.min()),
                       "original_mean": float(original_theta.mean()), "original_max": float(original_theta.max()),
                       "scaled_mean": float(original_theta.mean()) * args.theta_scale}
        with torch.no_grad():
            network.exc_neurons.theta.mul_(args.theta_scale)
        try:
            core.seed_everything(args.seed + epoch * 3 + 1)
            pair_labels, neuron_labels, pair_counts, neuron_counts, n_assigned, retry_stats = (
                core.build_ngram_tables(network, loaders[1], len(selected_classes), args, device))
            core.seed_everything(args.seed + epoch * 3 + 2)
            eval_metrics, matrices = core.evaluate(network, loaders[2], pair_counts, neuron_counts, len(selected_classes), args, device)
        finally:
            with torch.no_grad():
                network.exc_neurons.theta.copy_(original_theta)
            network.reset_state()
        result = eval_metrics["soft_2gram"]
        row = {"stage": epoch, "epoch": epoch, "round": epoch, "dataset": args.dataset,
               "remap_method": "identity" if epoch == 1 else effective_method,
               "failure_mode": args.failure_mode, "failure_after_updates": args.failure_after_updates,
               "accuracy": result["accuracy"], "balanced_accuracy": result["balanced_accuracy"],
               "macro_f1": result["macro_f1"], "correct": result["correct"], "tested": result["tested"],
               "training_examples": len(train_ids), "assignment_examples": n_assigned,
               "learned_two_grams": len(pair_labels),
               "incremental_significant_updates": int(incremental[physical].sum()),
               "cumulative_significant_updates": int(end_counts[physical].sum()),
               "incremental_mean_per_synapse": float(incremental[physical].mean()),
               "cumulative_mean_per_synapse": float(end_counts[physical].mean()),
               "max_updates_per_synapse": int(end_counts[physical].max()),
               "new_failed_synapses": int((failed & ~start_failed & physical).sum()),
               "cumulative_failed_synapses": int(failed[physical].sum()),
               "failed_fraction": float(failed[physical].mean()),
               "cumulative_absolute_weight_change": float(network.cumulative_absolute_changes.sum()),
               "incremental_absolute_weight_change": float(network.cumulative_absolute_changes.sum()) - start_abs,
               "mean_train_spikes": history[0]["mean_excitatory_spikes"],
               "mean_train_active_neurons": history[0]["mean_active_neurons"],
               "mean_test_spikes": result["mean_excitatory_spikes"],
               "mean_test_active_neurons": result["mean_active_neurons"],
               "training_seconds": training_seconds, "cycle_seconds": time.perf_counter()-start_time,
               "theta_scale_for_evaluation": args.theta_scale,
               "n_physical_plastic_synapses": network.n_physical_synapses,
               "n_output_neurons": network.n_neurons, "w_min": args.w_min, "w_max": 1.0}
        weights = network.input_exc.weight.detach().cpu().numpy()[physical]
        metrics = {**row, "soft_2gram": result, "assignment_retry_stats": retry_stats,
                   "theta": theta_stats, "class_names": class_names, "selected_classes": selected_classes.tolist(),
                   "weight_stats": {"min": float(weights.min()), "max": float(weights.max()),
                                    "mean": float(weights.mean()), "std": float(weights.std())}}
        serial_pairs = np.asarray([(a, b, label) for (a,b), label in pair_labels.items()], dtype=np.int64).reshape(-1,3)
        np.save(stage / "two_gram_labels.npy", serial_pairs)
        np.save(stage / "neuron_fallback_labels.npy", neuron_labels)
        np.save(stage / "soft_2gram_confusion.npy", matrices["soft_2gram"])
        np.save(stage / "weights.npy", network.input_exc.weight.detach().cpu().numpy())
        stage_config = {**config, "epoch": epoch, "output_dir": str(stage), "selected_classes": selected_classes.tolist()}
        (stage / "config.json").write_text(json.dumps(stage_config, indent=2))
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2))
        core.save_csv(history, stage / "training_history.csv")
        checkpoint = {"model_state_dict": network.state_dict(), "stage": epoch, "epoch": epoch,
                      "dataset": args.dataset, "args": stage_config, "class_names": class_names, "selected_classes": selected_classes.tolist(),
                      "accuracy": result["accuracy"], "evaluation_metrics": eval_metrics,
                      "evaluation_theta": theta_stats, "two_gram_labels": serial_pairs,
                      "neuron_fallback_labels": neuron_labels, "pair_counts": pair_counts,
                      "neuron_counts": neuron_counts}
        torch.save(checkpoint, stage / "local_diehl_cook_conductance.pth")
        summary.append(row)
        save_summary(root, summary)  # Persist each completed epoch before plotting diagnostic panels.
        save_histogram(stage, incremental, end_counts, physical)
        core.plot_local_maps(network, network.input_exc.weight, stage / "local_weight_heatmaps.png",
                             "Conductance G/G_high", args.max_plotted_neurons, "hot")
        core.plot_local_maps(network, network.significant_update_counts, stage / "cumulative_stress_heatmaps.png",
                             "Cumulative significant updates", args.max_plotted_neurons, "magma")
        core.plot_local_maps(network, torch.as_tensor(incremental), stage / "incremental_stress_heatmaps.png",
                             "Significant updates this cycle", args.max_plotted_neurons, "magma")
        core.plot_local_maps(network, network.failed_synapses.float(), stage / "failed_synapse_heatmaps.png",
                             "Failed physical synapses", args.max_plotted_neurons, "Reds")
        core.plot_aggregate_heatmap(network, network.input_exc.weight, stage / "mean_weight_by_input_pixel.png",
                                   "Mean physical conductance by physical input slot")
        core.plot_confusion(matrices["soft_2gram"], result["accuracy"], class_names,
                            stage / "soft_2gram_confusion.png", "Soft 2-gram")
        fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
        ax.hist(weights, bins=60, range=(args.w_min, 1.0 if args.w_min < 1 else 1.001))
        ax.set(xlabel="Physical conductance G/G_high", ylabel="Synapses")
        fig.savefig(stage / "weight_histogram.png", dpi=180)
        plt.close(fig)
        print(f"Accuracy {row['accuracy']:.3%}, failed {row['cumulative_failed_synapses']:,}/"
              f"{network.n_physical_synapses:,}")
        if args.stop_on_failure and row["cumulative_failed_synapses"] > 0:
            print(f"Stopping after completed life cycle {epoch}: synaptic failures detected.")
            break
    print(f"Results saved in {root.resolve()}")


if __name__ == "__main__":
    main()
