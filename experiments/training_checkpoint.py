"""Compare checkpoint datasets and consumed epoch schedules."""


def _data_identity(dataset, epochs):
    identity = {
        key: value for key, value in dataset.items()
        if key not in ("data_cpu_seconds", "data_wall_seconds", "train_order_sha256", "order_seeds")
    }
    for key in ("order_seeds", "train_order_sha256"):
        if key in dataset:
            if len(dataset[key]) < epochs:
                raise ValueError("checkpoint history exceeds its data schedule")
            identity[key] = dataset[key][:epochs]
    return identity
