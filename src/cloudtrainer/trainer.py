from dataclasses import dataclass


@dataclass
class TrainResult:
    model: object
    class_names: list
    best_val_accuracy: float
    history: list
    cancelled: bool = False


def _total_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:
        return 8.0  # conservative fallback


def _system_stats(device):
    """Best-effort GPU/RAM telemetry for one epoch.

    Every field is optional: if a library or device is missing the key is simply
    omitted, and the UI skips any metric it does not receive. Nothing here can
    fail the training run.
    """
    stats = {}
    try:
        import torch
        if device == "cuda" and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            stats["gpu_mem_used_gb"] = round((total - free) / 1e9, 2)
            stats["gpu_mem_total_gb"] = round(total / 1e9, 2)
            try:
                # Needs nvidia-ml; absent on some wheels, so it stays optional.
                stats["gpu_util"] = int(torch.cuda.utilization())
            except Exception:
                pass
    except Exception:
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        stats["ram_used_gb"] = round((vm.total - vm.available) / 1e9, 2)
        stats["ram_total_gb"] = round(vm.total / 1e9, 2)
    except Exception:
        pass
    return stats


def resolve_loading(params, n_train_items, total_ram_gb=None):
    """Decide DataLoader workers and whether to use the RAM cache.

    Training runs inside the web server's background thread. PyTorch's
    multiprocessing DataLoader workers fork that already-threaded process, which
    can deadlock (forking a multithreaded process is unsafe). So default to
    in-process loading (num_workers=0) and get speed from the single-process RAM
    cache: it decodes once, then feeds the GPU from memory. The cache is capped
    at ~40% of RAM so a huge dataset cannot exhaust memory. A user may still set
    num_workers explicitly (accepting the fork risk); with workers the cache is
    off, since per-worker caches duplicate and grow to N_workers x dataset.
    """
    num_workers = params.get("num_workers", 0)
    cache_ram = params.get("cache_ram", True) and num_workers == 0
    if cache_ram:
        ram = total_ram_gb if total_ram_gb is not None else _total_ram_gb()
        est_gb = n_train_items * 300 * 300 * 3 / 1e9
        if est_gb > 0.4 * ram:
            cache_ram = False
    return num_workers, cache_ram


def train_model(split, params, device, on_epoch=None, pretrained=True,
                should_stop=None, on_step=None):
    import copy
    import time
    import torch
    should_stop = should_stop or (lambda: False)
    from torch.utils.data import DataLoader
    from cloudtrainer.dataset import ImageItemsDataset, build_transforms
    from cloudtrainer.model import build_model
    from cloudtrainer.evaluate import compute_metrics

    import logging
    class_names = split.class_names

    num_workers, cache_ram = resolve_loading(params, len(split.train_items))
    if not cache_ram and params.get("cache_ram", True):
        logging.getLogger("cloudtrainer").info(
            "RAM cache disabled (num_workers=%d or dataset too large)", num_workers)

    train_ds = ImageItemsDataset(
        split.train_items, build_transforms(True, params.get("aug_intensity", "medium")),
        cache_ram=cache_ram)
    val_ds = ImageItemsDataset(
        split.val_items, build_transforms(False), cache_ram=cache_ram)

    pin = device == "cuda"
    dl_kwargs = {"num_workers": num_workers, "pin_memory": pin}
    if num_workers > 0:
        import multiprocessing as mp
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4
        # Spawn (not fork): training runs in the server's threaded process and
        # forking it can deadlock. Spawn starts a clean interpreter; it requires
        # a picklable dataset, which ImageItemsDataset now is.
        dl_kwargs["multiprocessing_context"] = mp.get_context("spawn")
    train_dl = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True, **dl_kwargs)
    val_dl = DataLoader(val_ds, batch_size=params["batch_size"], shuffle=False, **dl_kwargs)

    model = build_model(params["arch"], len(class_names), pretrained=pretrained,
                        freeze_backbone=params.get("freeze_backbone", False)).to(device)

    if params.get("class_weighted"):
        counts = [0] * len(class_names)
        for _, lbl in split.train_items:
            counts[lbl] += 1
        total = sum(counts)
        weights = torch.tensor([total / (len(counts) * c) if c else 0.0 for c in counts],
                               dtype=torch.float32, device=device)
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=params["lr"])

    total_epochs = params["epochs"]
    total_batches = len(train_dl)
    # Report intra-epoch progress ~100 times per epoch so the UI shows movement
    # during a long epoch without spamming a callback every batch.
    step_every = max(1, total_batches // 100)

    best_acc, best_state, history, no_improve = 0.0, None, [], 0
    cancelled = False
    for epoch in range(1, total_epochs + 1):
        if should_stop():
            cancelled = True
            break
        model.train()
        running = 0.0
        grad_sq_sum, n_grad = 0.0, 0
        t0 = time.time()
        for i, (x, y) in enumerate(train_dl):
            if should_stop():
                cancelled = True
                break
            if on_step and (i % step_every == 0 or i + 1 == total_batches):
                rate = (i + 1) / (time.time() - t0) if time.time() > t0 else 0.0
                on_step({"epoch": epoch, "total_epochs": total_epochs,
                         "batch": i + 1, "total_batches": total_batches,
                         "eta_s": round((total_batches - (i + 1)) / rate, 1) if rate else None})
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            # Sample the L2 gradient norm every 10th step. Reduced once per epoch
            # (single sync) so the metric costs almost nothing on the GPU.
            if i % 10 == 0:
                grads = [p.grad.detach() for p in trainable if p.grad is not None]
                if grads:
                    step_norm = torch.norm(torch.stack([g.norm() for g in grads]))
                    grad_sq_sum = grad_sq_sum + step_norm * step_norm
                    n_grad += 1
            optimizer.step()
            running += loss.item() * x.size(0)
        if cancelled:
            break
        epoch_time = time.time() - t0
        train_loss = running / max(1, len(train_ds))
        grad_norm = float((grad_sq_sum / n_grad) ** 0.5) if n_grad else 0.0
        throughput = len(train_ds) / epoch_time if epoch_time > 0 else 0.0

        model.eval()
        v_running, y_true, y_pred = 0.0, [], []
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                v_running += criterion(logits, y).item() * x.size(0)
                y_pred.extend(logits.argmax(1).cpu().tolist())
                y_true.extend(y.cpu().tolist())
        val_loss = v_running / max(1, len(val_ds))
        metrics = compute_metrics(y_true, y_pred, class_names) if y_true else {"accuracy": 0.0}
        val_acc = metrics["accuracy"]

        event = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                 "val_accuracy": val_acc, "lr": optimizer.param_groups[0]["lr"],
                 "grad_norm": grad_norm, "epoch_time_s": round(epoch_time, 2),
                 "throughput": round(throughput, 1)}
        event.update(_system_stats(device))
        history.append(event)
        if on_epoch:
            on_epoch(event)

        if val_acc > best_acc:
            best_acc, best_state, no_improve = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
            if no_improve >= params.get("patience", 5):
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model, class_names, best_acc, history, cancelled=cancelled)
