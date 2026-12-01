#!/bin/bash
source /home/ubuntu/venv312/bin/activate
S=/tmp/claude-1000/-home-ubuntu/2bedd1e8-dfed-4deb-b0a8-960b24d9670e/scratchpad
cd $S/video/libero_hi
export DATA=/lambda/nfs/Libero2/main/data/libero_data MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONHASHSEED=0
L90=/lambda/nfs/Libero2/main/outputs_israel/kw_v2_rn50_comp_k1l256n2_imgdrop001_notask_L90_20260719_082832/checkpoint_epoch_0019.pt
mkdir -p $S/video/hi/l90 $S/video/hi/swap
echo "== l90 $(date)"
python run_eval.py --checkpoint "$L90" --eval_benchmark libero_90 --task_indices "0,9,10,18,25,31,39,47,60,73" --eval_n_rollouts 1 --scheduler ddim --num_inference_steps 10 --save_video_dir "$S/video/hi/l90" --csv_path "$S/video/hi/l90.csv" --device cuda:0 2>&1 | grep -v Warning | tail -3
echo "== swap $(date)"
python run_eval.py --checkpoint "$L90" --eval_benchmark libero_90 --task_indices "10" --eval_n_rollouts 1 --scheduler ddim --num_inference_steps 10 --compositional_demo_dir "$S/web/out/pools/swap_env10_demo9" --save_video_dir "$S/video/hi/swap" --csv_path "$S/video/hi/swap.csv" --device cuda:0 2>&1 | grep -v Warning | tail -2
echo "== done $(date)"
