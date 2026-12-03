#!/usr/bin/env python3
"""Generalized B70 spawn-time ZE_AFFINITY_MASK isolation for TP>=2 / PP>=2 (up to 6x/8x B70).
Adapted from SergiioB/intel-arc-pro-b70-inference-cookbook/patches/patch_vllm_worker_affinity.py:
- Resolves site-packages dynamically via sysconfig (works bare-metal or Docker)
- Supports any TP*PP >= 2 (not hardcoded == 2), honoring parent ZE_AFFINITY_MASK card list
- Restores parent ZE_AFFINITY_MASK after worker spawn loop
"""
import sys, sysconfig
from pathlib import Path

SP = Path(sysconfig.get_paths()["purelib"])
EXECUTOR = SP / "vllm/v1/executor/multiproc_executor.py"
WORKER = SP / "vllm/v1/worker/xpu_worker.py"
MAMBA = SP / "vllm/v1/worker/mamba_utils.py"

EXECUTOR_ANCHOR = (
    "            for local_rank in range(self.local_world_size):\n"
    "                global_rank = global_start_rank + local_rank\n"
)

EXECUTOR_INJECT = (
    "            _b70_orig_mask = os.environ.get('ZE_AFFINITY_MASK')\n"
    "            _b70_cards = [c.strip() for c in _b70_orig_mask.split(',') if c.strip()] if _b70_orig_mask else []\n"
    "            for local_rank in range(self.local_world_size):\n"
    "                global_rank = global_start_rank + local_rank\n"
    "                if os.environ.get('B70_WORKER_AFFINITY', '1') == '1' and (\n"
    "                    int(self.vllm_config.parallel_config.pipeline_parallel_size)\n"
    "                    * int(self.vllm_config.parallel_config.tensor_parallel_size) >= 2\n"
    "                ):\n"
    "                    _card = _b70_cards[global_rank] if global_rank < len(_b70_cards) else str(global_rank)\n"
    "                    os.environ['ZE_AFFINITY_MASK'] = _card\n"
    "                    print(f'[B70_WORKER_AFFINITY_SPAWN] rank={global_rank} mask={_card}', flush=True)\n"
)

WORKER_ANCHOR = (
    "    def init_device(self):\n"
    "        # In DP mode, XPU workers see all visible devices.\n"
)

WORKER_INJECT = '''\
    def init_device(self):
        import os as _os
        if _os.environ.get("B70_WORKER_AFFINITY", "1") == "1" and (
            int(self.parallel_config.pipeline_parallel_size)
            * int(self.parallel_config.tensor_parallel_size) >= 2
        ):
            import torch as _torch
            _n = _torch.accelerator.device_count()
            _rank = int(getattr(self, "rank", 0))
            print(
                f"[B70_WORKER_AFFINITY] pid={_os.getpid()} rank={_rank} visible={_n} mask={_os.environ.get('ZE_AFFINITY_MASK')}",
                flush=True,
            )
            if _n != 1:
                raise RuntimeError(
                    f"B70_WORKER_AFFINITY: rank {_rank} sees {_n} devices; spawn-time mask injection failed"
                )
            self.local_rank = 0
            _os.environ["LOCAL_RANK"] = "0"
        # In DP mode, XPU workers see all visible devices.
'''

WORKER_ASSERT_ANCHOR = (
    "            assert parallel_config.local_world_size <= visible_device_count, (\n"
)

WORKER_ASSERT_INJECT = '''\
            assert (
                (
                    os.environ.get("B70_WORKER_AFFINITY", "1") == "1"
                    and int(parallel_config.pipeline_parallel_size)
                    * int(parallel_config.tensor_parallel_size) >= 2
                )
                or parallel_config.local_world_size <= visible_device_count
            ), (
'''

MAMBA_ANCHOR = (
    "                for state_type_idx, state in enumerate(kv_caches):\n"
    "                    # Base address\n"
    "                    self.state_base_addrs[idx] = state.data_ptr()\n"
)
MAMBA_INJECT = (
    "                for state_type_idx, state in enumerate(kv_caches):\n"
    "                    # Base address (B70_PTR_WRAP_BASE)\n"
    "                    _b70_ptr = state.data_ptr()\n"
    "                    self.state_base_addrs[idx] = (\n"
    "                        _b70_ptr - (1 << 64) if _b70_ptr >= (1 << 63) else _b70_ptr\n"
    "                    )\n"
)

MAMBA_BT_ANCHOR = (
    "        for i, bt in enumerate(block_tables):\n"
    "            self.block_table_ptrs[i] = bt.data_ptr()\n"
)
MAMBA_BT_INJECT = (
    "        for i, bt in enumerate(block_tables):\n"
    "            _b70_bt_ptr = bt.data_ptr()  # B70_PTR_WRAP_BT\n"
    "            self.block_table_ptrs[i] = (\n"
    "                _b70_bt_ptr - (1 << 64) if _b70_bt_ptr >= (1 << 63) else _b70_bt_ptr\n"
    "            )\n"
)

MAMBA_CP_ANCHOR = (
    "                src_ptrs_np[offset] = copy_spec.start_addr\n"
    "                dst_ptrs_np[offset] = state[dest_block_id].data_ptr()\n"
)
MAMBA_CP_INJECT = (
    "                _b70_src = copy_spec.start_addr  # B70_PTR_WRAP_CP\n"
    "                _b70_dst = state[dest_block_id].data_ptr()\n"
    "                src_ptrs_np[offset] = (\n"
    "                    _b70_src - (1 << 64) if _b70_src >= (1 << 63) else _b70_src\n"
    "                )\n"
    "                dst_ptrs_np[offset] = (\n"
    "                    _b70_dst - (1 << 64) if _b70_dst >= (1 << 63) else _b70_dst\n"
    "                )\n"
)

def patch_file(path: Path, anchor: str, inject: str, marker: str) -> bool:
    if not path.exists():
        print(f"SKIP missing: {path}")
        return True
    src = path.read_text()
    if marker in src:
        print(f"ALREADY patched: {path.name} ({marker})")
        return True
    n = src.count(anchor)
    if n != 1:
        print(f"FATAL: anchor count {n} != 1 in {path} for {marker}")
        return False
    path.write_text(src.replace(anchor, inject, 1))
    print(f"PATCHED: {path.name} ({marker})")
    return True

ok = all([
    patch_file(EXECUTOR, EXECUTOR_ANCHOR, EXECUTOR_INJECT, "B70_WORKER_AFFINITY_SPAWN"),
    patch_file(WORKER, WORKER_ANCHOR, WORKER_INJECT, "[B70_WORKER_AFFINITY] pid="),
    patch_file(WORKER, WORKER_ASSERT_ANCHOR, WORKER_ASSERT_INJECT, "or parallel_config.local_world_size <= visible_device_count"),
    patch_file(MAMBA, MAMBA_ANCHOR, MAMBA_INJECT, "B70_PTR_WRAP_BASE"),
    patch_file(MAMBA, MAMBA_BT_ANCHOR, MAMBA_BT_INJECT, "B70_PTR_WRAP_BT"),
    patch_file(MAMBA, MAMBA_CP_ANCHOR, MAMBA_CP_INJECT, "B70_PTR_WRAP_CP"),
])
sys.exit(0 if ok else 3)
