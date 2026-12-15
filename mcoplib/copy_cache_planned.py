"""Replay a HiSparse miss plan on the current GPU stream."""
import torch
import mcoplib.sgl_kernel


def copy_cache_planned(miss_src_locs, miss_dst_locs, miss_counts, num_real_reqs,
                       host_cache_k, host_cache_v, device_buffer_k, device_buffer_v,
                       item_size_bytes, *, is_mla=True, page_size=0,
                       skip_io=False):
    """Copy pinned host cache rows without changing residency or LRU state.

    Grid size is selected internally from plan shape, row layout and device.
    No caller block-count tuning or device-to-host count synchronization is needed.

    The installed operator selects the optimized large-batch schedule by default;
    small batches retain the lower-overhead original schedule.

    Plans have int64 sources, int32 destinations/counts and matching row strides.
    Only the first num_real_reqs[0] rows and miss_counts[r] entries are consumed.
    Caller must supply valid indices/counts and unique destination slots, and keep
    host storage alive and unchanged until stream completion. No CPU sync occurs.
    page_size=0 selects linear rows; positive values select DSv4 padded pages
    (576 value bytes and 8 scale bytes per token, item_size_bytes=584, MLA only).
    Pass empty tensors for the unused V arguments in MLA mode.
    """
    torch.ops.sgl_kernel.copy_cache_planned(
        miss_src_locs, miss_dst_locs, miss_counts, num_real_reqs,
        host_cache_k, host_cache_v, device_buffer_k, device_buffer_v,
        item_size_bytes, is_mla, page_size, skip_io)
