"""Shared GPU guard: query occupancy and select an authorized physical GPU UUID."""
import os
import subprocess


def select_idle_gpu(
    index,
    *,
    allowed_indices=(0, 1),
    allow_zero_util_with_min_free_mib=None,
    use_uuid=True,
):
    if index not in allowed_indices:
        raise ValueError(f"Only physical GPU {allowed_indices} is authorized")
    query_fields = (
        "uuid,name,memory.used,memory.free,utilization.gpu,driver_version"
        if allow_zero_util_with_min_free_mib is not None
        else "uuid,name,memory.used,utilization.gpu,driver_version"
    )
    result = subprocess.run([
        "nvidia-smi", "-i", str(index),
        f"--query-gpu={query_fields}",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True)
    parts = [x.strip() for x in result.stdout.strip().split(",")]
    if allow_zero_util_with_min_free_mib is not None:
        uuid, name, memory, free_memory, utilization, driver = parts
        if int(utilization) != 0 or int(free_memory) < int(allow_zero_util_with_min_free_mib):
            raise RuntimeError(
                f"GPU {index} is busy or lacks free memory "
                f"(util={utilization}%, free={free_memory}MiB < {allow_zero_util_with_min_free_mib}MiB)"
            )
    else:
        uuid, name, memory, utilization, driver = parts
        free_memory = None
        apps = subprocess.run(["nvidia-smi", "-i", str(index), "--query-compute-apps=pid", "--format=csv,noheader"], check=True, capture_output=True, text=True)
        if int(memory) != 0 or int(utilization) != 0 or apps.stdout.strip():
            raise RuntimeError(f"GPU {index} is occupied; refusing to run")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid if use_uuid else str(index)
    info = {"physical_index": index, "uuid": uuid, "name": name, "driver": driver}
    if free_memory is not None:
        info["memory_used_mib"] = int(memory)
        info["memory_free_mib"] = int(free_memory)
    return info

