from collections import deque
import csv
import os
import numpy as np
import torch
import cv2
from tqdm import tqdm


def _quat_to_axis_angle(quat):
    """Convert quaternion (x, y, z, w) to axis-angle (3,)."""
    # Ensure w >= 0 for shortest path
    if quat[3] < 0:
        quat = -quat
    # Angle
    w = np.clip(quat[3], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    # Axis
    sin_half = np.sqrt(1.0 - w * w)
    if sin_half < 1e-8:
        return np.zeros(3, dtype=np.float32)
    axis = quat[:3] / sin_half
    return (axis * angle).astype(np.float32)


class LiberoEvaluator:
    """Evaluates a policy on LIBERO benchmark tasks."""

    def __init__(self,
                 benchmark_name='libero_10',
                 img_size=128,
                 n_obs_steps=2,
                 n_action_steps=8,
                 max_steps=520,
                 n_rollouts_per_task=20,
                 success_hold_steps=10,
                 ori_dim=3,
                 task_embedding_format='none',
                 compositional_demo_dataset=None,
                 compose_n_demos=0,
                 encoder_stride=10,
                 rollout_start=0):
        from libero.libero import benchmark

        self.task_suite = benchmark.get_benchmark_dict()[benchmark_name]()
        self.n_tasks = self.task_suite.n_tasks
        self.img_size = img_size
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.n_rollouts_per_task = n_rollouts_per_task
        # First rollout (== init-state) index to evaluate. Default 0 keeps
        # every existing caller bit-identical. Raising it yields a rollout
        # window disjoint from [0, rollout_start) by construction.
        self.rollout_start = rollout_start
        self.success_hold_steps = success_hold_steps
        self.ori_dim = ori_dim  # 3 = axis-angle, 4 = quaternion
        self.task_embedding_format = task_embedding_format

        # Compositional demo support
        self.compositional_demo_dataset = compositional_demo_dataset
        self.compose_n_demos = compose_n_demos
        self.encoder_stride = encoder_stride

        # Build task-name → dataset-task-id mapping for compositional eval
        self._demo_task_name_to_id = {}
        if compositional_demo_dataset is not None:
            for tid, hdf5_path in enumerate(
                    compositional_demo_dataset.get_task_hdf5_paths()):
                name = os.path.basename(hdf5_path).replace('_demo.hdf5', '')
                self._demo_task_name_to_id[name] = tid

        # Pre-compute task embeddings for evaluation
        self._task_embeddings = None
        if task_embedding_format != 'none':
            from models.task_embedder import compute_task_embeddings
            descriptions = [
                self.task_suite.get_task(i).language
                for i in range(self.n_tasks)
            ]
            self._task_embeddings = compute_task_embeddings(
                descriptions, task_embedding_format)

    def _resolve_demo_task_id(self, task_name):
        """Map a benchmark task name to the dataset's task_id."""
        if task_name in self._demo_task_name_to_id:
            return self._demo_task_name_to_id[task_name]
        raise KeyError(
            f"Task '{task_name}' not found in demo dataset. "
            f"Available: {sorted(self._demo_task_name_to_id.keys())}")

    @torch.no_grad()
    def evaluate(self, policy, device='cuda:0', task_indices=None,
                 save_video_dir=None, csv_path=None):
        """
        Run evaluation rollouts.
        Returns: dict with per-task success rates and overall average.
        """
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        bddl_root = get_libero_path('bddl_files')

        if task_indices is None:
            task_indices = range(self.n_tasks)

        if save_video_dir is not None:
            os.makedirs(save_video_dir, exist_ok=True)

        # Set up CSV logging
        csv_file = None
        csv_writer = None
        if csv_path is not None:
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            csv_file = open(csv_path, 'w', newline='')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                'task_idx', 'task_name', 'success_rate',
                'successes', 'total_rollouts'])

        # Per-rollout CSV, written only when a non-zero rollout window is used.
        roll_file = None
        roll_writer = None
        if csv_path is not None and self.rollout_start > 0:
            roll_path = csv_path[:-4] + '_perroll.csv' \
                if csv_path.endswith('.csv') else csv_path + '_perroll.csv'
            roll_file = open(roll_path, 'w', newline='')
            roll_writer = csv.writer(roll_file)
            roll_writer.writerow([
                'task_idx', 'task_name', 'rollout', 'init_state_idx',
                'success'])

        policy.eval()
        results = {}
        all_success_rates = []

        for task_idx in tqdm(task_indices, desc="Evaluating tasks"):
            task = self.task_suite.get_task(task_idx)
            task_name = task.name
            init_states = self.task_suite.get_task_init_states(task_idx)

            # Compositional: produce conditioning latents once per task.
            # For task_id / t5 encoders, look up by dataset task_id (no demos
            # needed). For demo encoder, encode the demo trajectory.
            demo_latents = None
            encoder_type = getattr(policy, 'encoder_type', 'mlp')
            if (encoder_type in ('task_id', 't5')
                    and getattr(policy, 'compositional', False)):
                demo_task_id = self._resolve_demo_task_id(task_name)
                tid_tensor = torch.tensor(
                    [demo_task_id], dtype=torch.long, device=device)
                demo_latents = policy.encode_task_id(tid_tensor)
            elif (self.compositional_demo_dataset is not None
                    and self.compose_n_demos > 0):
                # Map benchmark task name → dataset task_id (they may differ
                # when the demo dataset is from a different benchmark split)
                demo_task_id = self._resolve_demo_task_id(task_name)
                demo_obs = self.compositional_demo_dataset.get_demo_obs_for_task(
                    demo_task_id, n_demos=self.compose_n_demos,
                    encoder_stride=self.encoder_stride)
                demo_obs_dev = {k: v.to(device) for k, v in demo_obs.items()}
                demo_latents = policy.encode_demos(demo_obs_dev)

            bddl_path = os.path.join(
                bddl_root, task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(
                bddl_file_name=bddl_path,
                camera_heights=self.img_size,
                camera_widths=self.img_size
            )

            successes = []
            # NO-WRAPAROUND GUARD: with rollout_start > 0 the window must fit
            # inside the init-state pool, otherwise indices would silently
            # re-roll states already used by the base cell and the extension
            # would not be disjoint.
            if self.rollout_start > 0:
                assert (self.rollout_start + self.n_rollouts_per_task
                        <= len(init_states)), (
                    f"rollout window [{self.rollout_start}, "
                    f"{self.rollout_start + self.n_rollouts_per_task}) exceeds "
                    f"init-state pool ({len(init_states)}) for task {task_idx} "
                    f"— would wrap around and re-roll base indices")
            for rollout_idx in range(
                    self.rollout_start,
                    self.rollout_start + self.n_rollouts_per_task):
                record_video = (save_video_dir is not None
                                and rollout_idx == self.rollout_start)
                frames = []

                # Reset environment
                env.reset()
                init_state_idx = rollout_idx % len(init_states)
                obs = env.set_init_state(init_states[init_state_idx])

                # Dummy actions for settling
                dummy_action = [0.0] * 6 + [-1.0]
                for _ in range(10):
                    obs, _, _, _ = env.step(dummy_action)

                if record_video:
                    frames.append(np.flipud(env.sim.render(camera_name='agentview', height=480, width=480)).copy())

                # Initialize obs history
                obs_history = deque(maxlen=self.n_obs_steps)
                obs_history.append(self._process_obs(obs))

                success_counter = 0
                step_count = 0
                task_succeeded = False

                while step_count < self.max_steps:
                    # Stack observation history
                    stacked_obs = self._stack_obs(
                        obs_history, self.n_obs_steps)
                    obs_dict = {
                        k: v.to(device) for k, v in stacked_obs.items()}

                    # Predict action chunk
                    task_emb = None
                    if self._task_embeddings is not None:
                        task_emb = self._task_embeddings[task_idx].unsqueeze(0).to(device)
                    result = policy.predict_action(
                        obs_dict, task_embedding=task_emb,
                        demo_latents=demo_latents)
                    actions = result['action'][0].cpu().numpy()

                    # Execute action chunk
                    for act_idx in range(min(
                            len(actions), self.max_steps - step_count)):
                        obs, reward, env_done, info = env.step(
                            actions[act_idx])
                        obs_history.append(self._process_obs(obs))
                        step_count += 1

                        if record_video:
                            frames.append(np.flipud(env.sim.render(camera_name='agentview', height=480, width=480)).copy())

                        # Check task success via LIBERO's success fn
                        if env.check_success():
                            success_counter += 1
                        else:
                            success_counter = 0

                        if success_counter >= self.success_hold_steps:
                            task_succeeded = True
                            break

                        if step_count >= self.max_steps:
                            break

                    if task_succeeded:
                        break

                successes.append(float(task_succeeded))

                # Per-rollout audit trail (only when a rollout window is in
                # use): records the GLOBAL rollout/init-state index so that
                # disjointness against the base cell is a literal set
                # difference.
                if roll_writer is not None:
                    roll_writer.writerow([
                        task_idx, task_name, rollout_idx, init_state_idx,
                        int(task_succeeded)])
                    roll_file.flush()

                if record_video and frames:
                    tag = "success" if task_succeeded else "fail"
                    # Sanitize task name for filename
                    safe_name = task_name.replace(' ', '_')[:80]
                    video_path = os.path.join(
                        save_video_dir,
                        f"task_{task_idx:03d}_{safe_name}_{tag}.mp4")
                    self._save_video(frames, video_path)

            env.close()
            task_sr = np.mean(successes)
            results[f'eval/task_{task_idx}_{task_name}_sr'] = task_sr
            all_success_rates.append(task_sr)

            # Write CSV row
            if csv_writer is not None:
                csv_writer.writerow([
                    task_idx, task_name, f'{task_sr:.3f}',
                    int(sum(successes)), len(successes)])
                csv_file.flush()

        results['eval/average_success_rate'] = np.mean(all_success_rates)

        # Write summary row
        if csv_writer is not None:
            csv_writer.writerow([
                '', 'AVERAGE', f'{results["eval/average_success_rate"]:.3f}',
                '', ''])
            csv_file.close()
        if roll_file is not None:
            roll_file.close()

        return results

    def _save_video(self, frames, path, fps=30):
        """Save a list of RGB frames as an mp4 video."""
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

    def _process_obs(self, obs):
        """Convert raw env obs dict to tensor format."""
        # Handle orientation: env always gives quat (4-dim),
        # convert to axis-angle if model expects 3-dim
        if self.ori_dim == 3:
            ori = _quat_to_axis_angle(obs['robot0_eef_quat'])
        else:
            ori = obs['robot0_eef_quat'].astype(np.float32)

        return {
            'agentview_image': torch.from_numpy(
                obs['agentview_image'].transpose(2, 0, 1)
                .astype(np.float32) / 255.0),
            'robot0_eye_in_hand_image': torch.from_numpy(
                obs['robot0_eye_in_hand_image'].transpose(2, 0, 1)
                .astype(np.float32) / 255.0),
            'robot0_eef_pos': torch.from_numpy(
                obs['robot0_eef_pos'].astype(np.float32)),
            'robot0_eef_ori': torch.from_numpy(ori),
            'robot0_gripper_qpos': torch.from_numpy(
                obs['robot0_gripper_qpos'].astype(np.float32)),
        }

    def _stack_obs(self, obs_history, n_steps):
        """Stack last n_steps observations, padding if needed."""
        obs_list = list(obs_history)
        while len(obs_list) < n_steps:
            obs_list.insert(0, obs_list[0])
        obs_list = obs_list[-n_steps:]

        stacked = {}
        for key in obs_list[0].keys():
            stacked[key] = torch.stack(
                [o[key] for o in obs_list], dim=0).unsqueeze(0)
        return stacked
