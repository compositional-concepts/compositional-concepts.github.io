import os
import zlib
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import h5py
import cv2
from tqdm import tqdm

from models.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


def create_indices(episode_ends, sequence_length, episode_mask,
                   pad_before=0, pad_after=0):
    """Build (buffer_start, buffer_end, sample_start, sample_end) tuples
    for episode-aware sequence sampling."""
    pad_before = min(max(pad_before, 0), sequence_length - 1)
    pad_after = min(max(pad_after, 0), sequence_length - 1)

    indices = []
    for i in range(len(episode_ends)):
        if not episode_mask[i]:
            continue
        start_idx = 0 if i == 0 else episode_ends[i - 1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx

        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        for idx in range(min_start, max_start + 1):
            buffer_start = max(idx, 0) + start_idx
            buffer_end = min(idx + sequence_length, episode_length) + start_idx
            start_offset = buffer_start - (idx + start_idx)
            end_offset = (idx + sequence_length + start_idx) - buffer_end
            sample_start = start_offset
            sample_end = sequence_length - end_offset
            indices.append([buffer_start, buffer_end,
                            sample_start, sample_end])
    return np.array(indices, dtype=np.int64)


def _pad_sequence(data, sample_start, sample_end, seq_len):
    """Pad a sequence chunk to full seq_len using edge values."""
    if sample_start == 0 and sample_end == seq_len:
        return data
    result = np.zeros((seq_len,) + data.shape[1:], dtype=data.dtype)
    result[sample_start:sample_end] = data
    if sample_start > 0:
        result[:sample_start] = data[0]
    if sample_end < seq_len:
        result[sample_end:] = data[-1]
    return result


class LiberoDataset(Dataset):
    # Mapping from canonical internal keys to possible HDF5 keys.
    # The first matching key found in the file is used.
    _KEY_ALIASES = {
        'agentview_image': ['agentview_image', 'agentview_rgb'],
        'eye_in_hand_image': ['robot0_eye_in_hand_image', 'eye_in_hand_rgb'],
        'eef_pos': ['robot0_eef_pos', 'ee_pos'],
        'eef_ori': ['robot0_eef_quat', 'ee_ori'],
        'gripper_qpos': ['robot0_gripper_qpos', 'gripper_states'],
    }

    def __init__(self,
                 dataset_dir,
                 shape_meta,
                 horizon=16,
                 pad_before=1,
                 pad_after=7,
                 n_obs_steps=2,
                 img_size=128,
                 max_demos_per_task=None,
                 seed=42,
                 in_memory=False,
                 compose_n_demos=0,
                 encoder_stride=1,
                 use_demo_cache=False,
                 fixed_demo_indices=False,
                 autoencode_context=False,
                 demo_indices=None):
        super().__init__()
        self.shape_meta = shape_meta
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.img_size = img_size
        self.in_memory = in_memory
        self.compose_n_demos = compose_n_demos
        self.encoder_stride = encoder_stride
        self.use_demo_cache = use_demo_cache
        # When True, always return the first compose_n_demos episode indices
        # for each task instead of random sampling. Used to test whether demo
        # variance during training is what regularizes the policy.
        self.fixed_demo_indices = fixed_demo_indices
        demo_indices_map = demo_indices
        # When True, condition on the sample's OWN episode (context = target):
        # the strict autoencoding limit (COMET / Decomp-Diffusion regime).
        self.autoencode_context = autoencode_context
        assert not (fixed_demo_indices and autoencode_context), \
            "fixed_demo_indices and autoencode_context are mutually exclusive"

        # Discover HDF5 files — sort by task name (filename without
        # _demo.hdf5 suffix) to match LIBERO benchmark task ordering
        def _task_sort_key(path):
            return os.path.basename(path).replace('_demo.hdf5', '')

        hdf5_files = sorted(glob.glob(os.path.join(dataset_dir, '*.hdf5')),
                            key=_task_sort_key)
        if len(hdf5_files) == 0:
            hdf5_files = sorted(glob.glob(
                os.path.join(dataset_dir, '**', '*.hdf5'), recursive=True),
                key=_task_sort_key)
        assert len(hdf5_files) > 0, \
            f"No HDF5 files found in {dataset_dir}"

        # Auto-detect HDF5 key names from the first file
        self._hdf5_keys = {}
        with h5py.File(hdf5_files[0], 'r') as f:
            demo0 = f['data']['demo_0']
            obs_keys = set(demo0['obs'].keys())
            for canonical, aliases in self._KEY_ALIASES.items():
                for alias in aliases:
                    if alias in obs_keys:
                        self._hdf5_keys[canonical] = alias
                        break
                assert canonical in self._hdf5_keys, \
                    f"Could not find HDF5 key for '{canonical}' " \
                    f"(tried {aliases}, found {obs_keys})"
            # Detect orientation dimension (4 = quat, 3 = axis-angle)
            ori_key = self._hdf5_keys['eef_ori']
            self.ori_dim = demo0['obs'][ori_key].shape[1]

        print(f"HDF5 key mapping: {self._hdf5_keys} "
              f"(ori_dim={self.ori_dim})")

        # Scan all episodes
        self.episodes = []  # (hdf5_path, demo_key, length)
        episode_ends = []
        total = 0

        for hdf5_path in tqdm(hdf5_files, desc="Scanning HDF5 files"):
            with h5py.File(hdf5_path, 'r') as f:
                data_group = f['data']
                n_demos = len([k for k in data_group.keys()
                               if k.startswith('demo_')])
                task_name = os.path.basename(hdf5_path).replace('_demo.hdf5', '')
                if demo_indices_map is not None:
                    # Explicit indices (e.g. the paper's recorded draws).
                    demo_indices = [int(i) for i in demo_indices_map[task_name]]
                    print(f"  {task_name}: selected demos {demo_indices} (from file)")
                elif max_demos_per_task is not None and max_demos_per_task < n_demos:
                    # Deterministic draw: depends only on the seed and task name.
                    rng = np.random.RandomState(
                        (seed + zlib.crc32(task_name.encode())) % (2**31))
                    demo_indices = sorted(rng.choice(n_demos, max_demos_per_task, replace=False))
                    print(f"  {task_name}: selected demos {demo_indices} "
                          f"(seed={seed}, {max_demos_per_task}/{n_demos})")
                else:
                    demo_indices = list(range(n_demos))
                for i in demo_indices:
                    demo_key = f'demo_{i}'
                    T = data_group[demo_key]['actions'].shape[0]
                    self.episodes.append((hdf5_path, demo_key, T))
                    total += T
                    episode_ends.append(total)

        self.total_steps = total
        episode_ends_np = np.array(episode_ends)
        episode_mask = np.ones(len(episode_ends_np), dtype=bool)

        # Build task_id mapping: each unique HDF5 file = one task
        # Sort by task name to match LIBERO benchmark ordering
        unique_hdf5 = sorted(set(ep[0] for ep in self.episodes),
                             key=_task_sort_key)
        hdf5_to_task_id = {p: i for i, p in enumerate(unique_hdf5)}
        self._task_hdf5_paths = unique_hdf5
        self._episode_task_ids = np.array(
            [hdf5_to_task_id[ep[0]] for ep in self.episodes],
            dtype=np.int64)

        # Build sequence indices
        self.indices = create_indices(
            episode_ends_np, horizon, episode_mask,
            pad_before, pad_after)
        assert len(self.indices) > 0, "No valid sequences found"

        # Preload low-dim data and actions (always — they're small)
        print(f"Loading {total} steps from {len(self.episodes)} episodes...")
        self.all_actions = np.zeros((total, 7), dtype=np.float32)
        self.all_eef_pos = np.zeros((total, 3), dtype=np.float32)
        self.all_eef_ori = np.zeros((total, self.ori_dim), dtype=np.float32)
        self.all_gripper_qpos = np.zeros((total, 2), dtype=np.float32)

        if in_memory:
            self.all_agentview = np.zeros(
                (total, img_size, img_size, 3), dtype=np.uint8)
            self.all_eye_in_hand = np.zeros(
                (total, img_size, img_size, 3), dtype=np.uint8)

        k_img_a = self._hdf5_keys['agentview_image']
        k_img_e = self._hdf5_keys['eye_in_hand_image']
        k_pos = self._hdf5_keys['eef_pos']
        k_ori = self._hdf5_keys['eef_ori']
        k_grip = self._hdf5_keys['gripper_qpos']

        idx = 0
        for (hdf5_path, demo_key, T) in tqdm(
                self.episodes, desc="Loading data"):
            with h5py.File(hdf5_path, 'r') as f:
                demo = f['data'][demo_key]
                sl = slice(idx, idx + T)
                self.all_actions[sl] = demo['actions'][:]
                self.all_eef_pos[sl] = demo['obs'][k_pos][:]
                self.all_eef_ori[sl] = demo['obs'][k_ori][:]
                self.all_gripper_qpos[sl] = demo['obs'][k_grip][:]

                if in_memory:
                    imgs_a = demo['obs'][k_img_a][:]
                    imgs_e = demo['obs'][k_img_e][:]
                    for t in range(T):
                        self.all_agentview[idx + t] = cv2.resize(
                            imgs_a[t], (img_size, img_size))
                        self.all_eye_in_hand[idx + t] = cv2.resize(
                            imgs_e[t], (img_size, img_size))
                idx += T

        # For lazy loading: store episode boundaries for finding file/demo
        self._episode_starts = np.array(
            [0] + episode_ends[:-1], dtype=np.int64)
        self._episode_ends = np.array(episode_ends, dtype=np.int64)

        # Compositional demo support
        self._task_to_episodes = {}
        self._max_demo_len = 0
        if compose_n_demos > 0:
            for ep_idx, tid in enumerate(self._episode_task_ids):
                self._task_to_episodes.setdefault(int(tid), []).append(ep_idx)
            for ep in self.episodes:
                eff_T = len(range(0, ep[2], encoder_stride))
                self._max_demo_len = max(self._max_demo_len, eff_T)
            print(f"Compositional: {compose_n_demos} demos/sample, "
                  f"stride={encoder_stride}, max_demo_len={self._max_demo_len}")

        print(f"Dataset: {len(self.indices)} sequences, "
              f"{len(self.episodes)} episodes, {total} total steps")

    @property
    def max_demo_len(self):
        return self._max_demo_len

    def __len__(self):
        return len(self.indices)

    def _load_images_lazy(self, buffer_start, buffer_end):
        """Load and resize images from HDF5 on-the-fly."""
        n = buffer_end - buffer_start
        agentview = np.zeros(
            (n, self.img_size, self.img_size, 3), dtype=np.uint8)
        eye_in_hand = np.zeros(
            (n, self.img_size, self.img_size, 3), dtype=np.uint8)

        k_img_a = self._hdf5_keys['agentview_image']
        k_img_e = self._hdf5_keys['eye_in_hand_image']

        # Find which episodes this range spans
        ep_idx = np.searchsorted(self._episode_ends, buffer_start, side='right')

        pos = buffer_start
        out_idx = 0
        while pos < buffer_end:
            ep_start = self._episode_starts[ep_idx]
            ep_end = self._episode_ends[ep_idx]
            hdf5_path, demo_key, _ = self.episodes[ep_idx]

            # Range within this episode
            local_start = pos - ep_start
            local_end = min(buffer_end, ep_end) - ep_start
            chunk_len = local_end - local_start

            with h5py.File(hdf5_path, 'r') as f:
                demo = f['data'][demo_key]
                imgs_a = demo['obs'][k_img_a][
                    local_start:local_end]
                imgs_e = demo['obs'][k_img_e][
                    local_start:local_end]
                for j in range(chunk_len):
                    agentview[out_idx + j] = cv2.resize(
                        imgs_a[j], (self.img_size, self.img_size))
                    eye_in_hand[out_idx + j] = cv2.resize(
                        imgs_e[j], (self.img_size, self.img_size))

            out_idx += chunk_len
            pos += chunk_len
            ep_idx += 1

        return agentview, eye_in_hand

    def _load_demos(self, task_id):
        """Load N full demo trajectories for the given task (subsampled by stride)."""
        ep_indices = self._task_to_episodes[int(task_id)]
        N = self.compose_n_demos
        sampled = np.random.choice(
            ep_indices, N, replace=len(ep_indices) < N)

        demo_T = self._max_demo_len
        img_sz = self.img_size
        k_img_a = self._hdf5_keys['agentview_image']
        k_img_e = self._hdf5_keys['eye_in_hand_image']

        all_agentview = np.zeros((N, demo_T, img_sz, img_sz, 3), dtype=np.uint8)
        all_eye_in_hand = np.zeros((N, demo_T, img_sz, img_sz, 3), dtype=np.uint8)
        all_eef_pos = np.zeros((N, demo_T, 3), dtype=np.float32)
        all_eef_ori = np.zeros((N, demo_T, self.ori_dim), dtype=np.float32)
        all_gripper = np.zeros((N, demo_T, 2), dtype=np.float32)

        stride = self.encoder_stride
        for n, ep_idx in enumerate(sampled):
            ep_start = int(self._episode_starts[ep_idx])
            ep_end = int(self._episode_ends[ep_idx])
            ep_len = ep_end - ep_start
            eff_T = len(range(0, ep_len, stride))

            # Low-dim from preloaded arrays (stride via slice)
            all_eef_pos[n, :eff_T] = self.all_eef_pos[ep_start:ep_end:stride]
            all_eef_ori[n, :eff_T] = self.all_eef_ori[ep_start:ep_end:stride]
            all_gripper[n, :eff_T] = self.all_gripper_qpos[ep_start:ep_end:stride]

            # Pad by repeating final frame
            if eff_T < demo_T:
                all_eef_pos[n, eff_T:] = all_eef_pos[n, eff_T - 1]
                all_eef_ori[n, eff_T:] = all_eef_ori[n, eff_T - 1]
                all_gripper[n, eff_T:] = all_gripper[n, eff_T - 1]

            # Images
            if self.in_memory:
                all_agentview[n, :eff_T] = self.all_agentview[ep_start:ep_end:stride]
                all_eye_in_hand[n, :eff_T] = self.all_eye_in_hand[ep_start:ep_end:stride]
            else:
                hdf5_path, demo_key, _ = self.episodes[ep_idx]
                with h5py.File(hdf5_path, 'r') as f:
                    demo = f['data'][demo_key]
                    imgs_a = demo['obs'][k_img_a][::stride]
                    imgs_e = demo['obs'][k_img_e][::stride]
                    for j in range(eff_T):
                        all_agentview[n, j] = cv2.resize(
                            imgs_a[j], (img_sz, img_sz))
                        all_eye_in_hand[n, j] = cv2.resize(
                            imgs_e[j], (img_sz, img_sz))

            if eff_T < demo_T:
                all_agentview[n, eff_T:] = all_agentview[n, eff_T - 1]
                all_eye_in_hand[n, eff_T:] = all_eye_in_hand[n, eff_T - 1]

        # Convert: uint8 HWC -> float32 CHW [0, 1]
        return {
            'agentview_image': torch.from_numpy(
                all_agentview.transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0),
            'robot0_eye_in_hand_image': torch.from_numpy(
                all_eye_in_hand.transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0),
            'robot0_eef_pos': torch.from_numpy(all_eef_pos),
            'robot0_eef_ori': torch.from_numpy(all_eef_ori),
            'robot0_gripper_qpos': torch.from_numpy(all_gripper),
        }

    def get_demo_obs_for_task(self, task_id, n_demos=None, encoder_stride=None):
        """Load demo obs for a specific task (for evaluation).
        Returns: {key: (1, N, demo_T, *shape)} with batch dim=1.
        """
        orig_n = self.compose_n_demos
        orig_s = self.encoder_stride
        if n_demos is not None:
            self.compose_n_demos = n_demos
        if encoder_stride is not None:
            self.encoder_stride = encoder_stride
        # Ensure _task_to_episodes is built
        if not self._task_to_episodes:
            for ep_idx, tid in enumerate(self._episode_task_ids):
                self._task_to_episodes.setdefault(int(tid), []).append(ep_idx)
            for ep in self.episodes:
                eff_T = len(range(0, ep[2], self.encoder_stride))
                self._max_demo_len = max(self._max_demo_len, eff_T)
        demo_obs = self._load_demos(task_id)
        self.compose_n_demos = orig_n
        self.encoder_stride = orig_s
        # Add batch dim
        return {k: v.unsqueeze(0) for k, v in demo_obs.items()}

    def __getitem__(self, idx):
        buffer_start, buffer_end, sample_start, sample_end = \
            self.indices[idx]
        T = self.horizon

        # Actions
        action_chunk = self.all_actions[buffer_start:buffer_end]
        action = _pad_sequence(action_chunk, sample_start, sample_end, T)

        # Low-dim obs
        eef_pos_chunk = self.all_eef_pos[buffer_start:buffer_end]
        eef_pos = _pad_sequence(eef_pos_chunk, sample_start, sample_end, T)

        eef_ori_chunk = self.all_eef_ori[buffer_start:buffer_end]
        eef_ori = _pad_sequence(eef_ori_chunk, sample_start, sample_end, T)

        gripper_chunk = self.all_gripper_qpos[buffer_start:buffer_end]
        gripper = _pad_sequence(gripper_chunk, sample_start, sample_end, T)

        # Images
        if self.in_memory:
            agentview_chunk = self.all_agentview[buffer_start:buffer_end]
            eye_in_hand_chunk = self.all_eye_in_hand[buffer_start:buffer_end]
        else:
            agentview_chunk, eye_in_hand_chunk = \
                self._load_images_lazy(buffer_start, buffer_end)

        agentview = _pad_sequence(
            agentview_chunk, sample_start, sample_end, T)
        eye_in_hand = _pad_sequence(
            eye_in_hand_chunk, sample_start, sample_end, T)

        # Convert images: uint8 HWC -> float32 CHW [0, 1]
        agentview_t = torch.from_numpy(
            agentview.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
        eye_in_hand_t = torch.from_numpy(
            eye_in_hand.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)

        obs_dict = {
            'agentview_image': agentview_t,
            'robot0_eye_in_hand_image': eye_in_hand_t,
            'robot0_eef_pos': torch.from_numpy(eef_pos),
            'robot0_eef_ori': torch.from_numpy(eef_ori),
            'robot0_gripper_qpos': torch.from_numpy(gripper),
        }

        # Task ID: find which episode this sample belongs to
        ep_idx = np.searchsorted(
            self._episode_ends, buffer_start, side='right')
        task_id = self._episode_task_ids[ep_idx]

        result = {
            'obs': obs_dict,
            'action': torch.from_numpy(action),
            'task_id': torch.tensor(task_id, dtype=torch.long),
        }

        if self.compose_n_demos > 0:
            if self.use_demo_cache:
                ep_indices = self._task_to_episodes[int(task_id)]
                if self.autoencode_context:
                    # context = target: the sample's own episode, repeated
                    sampled = np.full(self.compose_n_demos, int(ep_idx),
                                      dtype=np.int64)
                elif self.fixed_demo_indices:
                    n = self.compose_n_demos
                    if len(ep_indices) >= n:
                        sampled = np.asarray(ep_indices[:n], dtype=np.int64)
                    else:
                        sampled = np.asarray(
                            list(ep_indices) + [ep_indices[-1]] * (n - len(ep_indices)),
                            dtype=np.int64)
                else:
                    sampled = np.random.choice(
                        ep_indices, self.compose_n_demos,
                        replace=len(ep_indices) < self.compose_n_demos)
                result['demo_ep_indices'] = torch.from_numpy(
                    sampled.astype(np.int64))
            else:
                result['demo_obs'] = self._load_demos(task_id)

        return result

    def get_task_hdf5_paths(self):
        """Return ordered list of HDF5 paths, indexed by task_id."""
        return list(self._task_hdf5_paths)

    def get_normalizer(self):
        """Compute normalizer from loaded dataset statistics."""
        normalizer = LinearNormalizer()

        # Action normalizer: fit limits mode
        normalizer['action'] = SingleFieldLinearNormalizer.create_fit(
            torch.from_numpy(self.all_actions))

        # Image normalizers: scale [0,1] to [-1,1]
        img_scale = np.array([2.0], dtype=np.float32)
        img_offset = np.array([-1.0], dtype=np.float32)
        img_stats = {
            'min': np.array([0.0], dtype=np.float32),
            'max': np.array([1.0], dtype=np.float32),
            'mean': np.array([0.5], dtype=np.float32),
            'std': np.array([0.25], dtype=np.float32),
        }
        for key in ['agentview_image', 'robot0_eye_in_hand_image']:
            normalizer[key] = SingleFieldLinearNormalizer.create_manual(
                scale=img_scale, offset=img_offset,
                input_stats_dict=img_stats)

        # Low-dim normalizers: fit limits mode
        for key, data in [
                ('robot0_eef_pos', self.all_eef_pos),
                ('robot0_eef_ori', self.all_eef_ori),
                ('robot0_gripper_qpos', self.all_gripper_qpos)]:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                torch.from_numpy(data))

        return normalizer


class LiberoFullEpisodeDataset(Dataset):
    """Wraps a LiberoDataset to return full episodes padded to a common length.

    Each sample is one complete episode with:
      - obs:         first n_obs_steps frames only (initial state conditioning)
      - action:      full episode actions, padded to padded_len with last-frame repeat
      - action_mask: 1.0 for real timesteps, 0.0 for padding
      - task_id, demo_ep_indices / demo_obs: same as base dataset
    """

    def __init__(self, base_dataset):
        super().__init__()
        self.base = base_dataset

        # Max episode length, rounded up to nearest multiple of 8 (UNet compat)
        max_ep_len = max(ep[2] for ep in base_dataset.episodes)
        self.padded_len = ((max_ep_len + 7) // 8) * 8

        print(f"FullEpisodeDataset: {len(base_dataset.episodes)} episodes, "
              f"max_ep_len={max_ep_len}, padded_len={self.padded_len}")

    def __len__(self):
        return len(self.base.episodes)

    def __getitem__(self, idx):
        base = self.base
        ep_start = int(base._episode_starts[idx])
        ep_end = int(base._episode_ends[idx])
        ep_len = ep_end - ep_start
        T = self.padded_len
        To = base.n_obs_steps

        # --- Full episode actions, padded ---
        actions = np.zeros((T, 7), dtype=np.float32)
        actions[:ep_len] = base.all_actions[ep_start:ep_end]
        if ep_len < T:
            actions[ep_len:] = actions[ep_len - 1]

        # --- Loss mask ---
        action_mask = np.zeros(T, dtype=np.float32)
        action_mask[:ep_len] = 1.0

        # --- Observations: first n_obs_steps frames ---
        obs_end = min(ep_start + To, ep_end)
        actual_obs = obs_end - ep_start

        eef_pos = np.zeros((To, 3), dtype=np.float32)
        eef_pos[:actual_obs] = base.all_eef_pos[ep_start:obs_end]
        if actual_obs < To:
            eef_pos[actual_obs:] = eef_pos[actual_obs - 1]

        eef_ori = np.zeros((To, base.ori_dim), dtype=np.float32)
        eef_ori[:actual_obs] = base.all_eef_ori[ep_start:obs_end]
        if actual_obs < To:
            eef_ori[actual_obs:] = eef_ori[actual_obs - 1]

        gripper = np.zeros((To, 2), dtype=np.float32)
        gripper[:actual_obs] = base.all_gripper_qpos[ep_start:obs_end]
        if actual_obs < To:
            gripper[actual_obs:] = gripper[actual_obs - 1]

        # Images
        if base.in_memory:
            agentview_raw = np.zeros(
                (To, base.img_size, base.img_size, 3), dtype=np.uint8)
            eye_in_hand_raw = np.zeros(
                (To, base.img_size, base.img_size, 3), dtype=np.uint8)
            agentview_raw[:actual_obs] = base.all_agentview[ep_start:obs_end]
            eye_in_hand_raw[:actual_obs] = base.all_eye_in_hand[ep_start:obs_end]
            if actual_obs < To:
                agentview_raw[actual_obs:] = agentview_raw[actual_obs - 1]
                eye_in_hand_raw[actual_obs:] = eye_in_hand_raw[actual_obs - 1]
        else:
            agentview_raw, eye_in_hand_raw = \
                base._load_images_lazy(ep_start, obs_end)
            # Pad if actual_obs < To
            if actual_obs < To:
                pad_a = np.tile(agentview_raw[-1:], (To - actual_obs, 1, 1, 1))
                pad_e = np.tile(eye_in_hand_raw[-1:], (To - actual_obs, 1, 1, 1))
                agentview_raw = np.concatenate([agentview_raw, pad_a], axis=0)
                eye_in_hand_raw = np.concatenate(
                    [eye_in_hand_raw, pad_e], axis=0)

        agentview_t = torch.from_numpy(
            agentview_raw.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
        eye_in_hand_t = torch.from_numpy(
            eye_in_hand_raw.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)

        obs_dict = {
            'agentview_image': agentview_t,
            'robot0_eye_in_hand_image': eye_in_hand_t,
            'robot0_eef_pos': torch.from_numpy(eef_pos),
            'robot0_eef_ori': torch.from_numpy(eef_ori),
            'robot0_gripper_qpos': torch.from_numpy(gripper),
        }

        task_id = base._episode_task_ids[idx]

        result = {
            'obs': obs_dict,
            'action': torch.from_numpy(actions),
            'action_mask': torch.from_numpy(action_mask),
            'task_id': torch.tensor(task_id, dtype=torch.long),
        }

        # Compositional demo support (same logic as base dataset)
        if base.compose_n_demos > 0:
            if base.use_demo_cache:
                ep_indices = base._task_to_episodes[int(task_id)]
                if getattr(base, 'autoencode_context', False):
                    # context = target: this sequence sample's own episode
                    sampled = np.full(base.compose_n_demos, int(idx),
                                      dtype=np.int64)
                elif getattr(base, 'fixed_demo_indices', False):
                    n = base.compose_n_demos
                    if len(ep_indices) >= n:
                        sampled = np.asarray(ep_indices[:n], dtype=np.int64)
                    else:
                        sampled = np.asarray(
                            list(ep_indices) + [ep_indices[-1]] * (n - len(ep_indices)),
                            dtype=np.int64)
                else:
                    sampled = np.random.choice(
                        ep_indices, base.compose_n_demos,
                        replace=len(ep_indices) < base.compose_n_demos)
                result['demo_ep_indices'] = torch.from_numpy(
                    sampled.astype(np.int64))
            else:
                result['demo_obs'] = base._load_demos(task_id)

        return result
