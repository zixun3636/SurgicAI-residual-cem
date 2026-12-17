# 演化學習對於手術機器人插針子任務之優化

國立清華大學資訊工程學系 115 學年度大學部專題｜國科會 115 年度大專學生研究計畫
專題學生：蘇梓勛、梁皓翔

本專案在 [SurgicAI](https://github.com/surgical-robotics-ai/SurgicAI) 的插針（Insert）子任務上，研究如何讓既有策略在命令偏差下仍能完成插針。我們凍結 TD3-HER-BC 基礎策略，訓練殘差策略提供修正，再以交叉熵方法（CEM）搜尋殘差輸出的縮放與偏移參數，並由命令與位姿回饋在線估計偏差方向，依估計結果切換校正參數。

> 本 repository 由 SurgicAI 原始程式碼修改而來，原專案說明保留於本頁下方。

## 最新進度：SARC（六軸自適應殘差補償）與五階段 AMBF 公平級聯評估（2026-12）

在前述單一方向 CEM 的基礎上，最新策略已升級為 **SARC（Six-Axis Adaptive Residual Compensation）**，並重建 WSL Ubuntu 22.04 下的 **ROS Noetic + AMBF Docker 模擬環境**，完成五階段（`Approach → Place → Insert → Regrasp → Pullout`）實機物理驗證：

- **最新鎖定策略（僅保留最終模型與必要程式，位於 `TrainingLab/`）**：
  - 凍結基礎策略：`TrainingLab/assets/weights/base_705000.zip`（TD3-HER-BC，705k 步，`0.2 mm / 2.0°`）
  - 4 步歷史殘差策略：`TrainingLab/assets/weights/sarc_residual_gain10_1258410.zip`（TD3，256×3，1,258,410 步）
  - 8 維 CEM 校準＋觀測式六軸方向／幅度辨識補償器：`TrainingLab/assets/cem_candidate1/`（`candidate1`）＋ `TrainingLab/code/adaptive_bias.py`
- **五階段評估關鍵改進（`TrainingLab/eval_multistage_cascade.py`）**：
  - **無重訓角度斷崖修復（預設 `--fix-angle-cliff`）**：進關標準化＋就近展開、中途連續展開＋遲滯回正（根除 `Pullout` 跨 ±180° 累加發散至 460°–1567°）、雙歐拉分支等價判定＋SO(3) 測地線角量測、`measured_cp()` 跨界展開。
  - **跨模型原生步長公平切換（預設 `--insert-step-mode native`）**：第 1、2、4、5 關皆使用統一官方步長（`RL/Env_info/high_level_step_size.txt`），第 3 關 `Insert` 依各模型訓練原生步長執行（`official` 為 `1.0 mm / 3.0°`，`base705k / sarc_residual / sarc` 為 `0.2 mm / 2.0°`），並同步比較命令／實測物理軌跡長度與實體追蹤誤差。
- **10 回合 Headless 無干擾五階段公平實測結果（Seeds `1000..1009`，詳見 [`TrainingLab/multistage_evals/20261217_natural_native_10ep/REPORT.md`](TrainingLab/multistage_evals/20261217_natural_native_10ep/REPORT.md)）**：

| 方法 | `Insert` 原生步長 | `P(Insert \| Place)` | 全程完賽率 | Insert 實測軌跡長 (mm) | Insert 命令／實測落差 (mm / SO(3) deg) | Needle→Exit1 (mm) |
|---|---|---|---|---|---|---|
| `official` | `1.0 mm / 3.0°` | 8/9 (88.9%) | 7/10 (70.0%) | 21.83 | 7.07 / 16.50° | 6.28 |
| `base705k` | `0.2 mm / 2.0°` | 7/9 (77.8%) | 6/10 (60.0%) | 18.55 | 4.07 / 18.84° | 4.97 |
| `sarc_residual` | `0.2 mm / 2.0°` | **9/9 (100.0%)** | **8/10 (80.0%)** | 19.31 | 5.34 / 19.35° | 5.16 |
| **`sarc`** | `0.2 mm / 2.0°` | **9/9 (100.0%)** | **8/10 (80.0%)** | **18.16** | **3.75** / 17.27° | **4.88** |

> 註：Seed `1009` 四個方法皆於共用的第 1 關 `Approach` 失敗，9/10 回合進入 `Insert`。

### 最新精簡檔案結構（`TrainingLab/` 與 `ros-sim/`）

| 內容 | 路徑 |
|---|---|
| SARC 核心（六軸補償、4 步歷史殘差、複合干擾、AMBF 地標相容） | `TrainingLab/code/adaptive_bias.py`、`six_axis_env.py`、`compound_env.py`、`command_insert_env.py`、`utils/scene_compat.py` |
| 最新鎖定權重與 8D CEM 參數 | `TrainingLab/assets/weights/base_705000.zip`、`sarc_residual_gain10_1258410.zip`、`TrainingLab/assets/cem_candidate1/` |
| 五階段公平評估與離線單元測試 | `TrainingLab/eval_multistage_cascade.py`、`TrainingLab/tests/test_multistage_cascade.py`、`test_adaptive_bias.py` |
| ROS Noetic + AMBF Docker 與一鍵測試套件 | `ros-sim/Dockerfile`、`enter-ros.sh`、`run-ambf.sh`、`run-multistage-eval.sh`、`run-fair-multistage-suite.sh`、`verify_ros_ambf.sh` |

```bash
# 1. 離線驗證角度斷崖修復與步長切換邏輯（免啟動 AMBF）
python3 TrainingLab/tests/test_multistage_cascade.py -v

# 2. 若在 Ubuntu 22.04 WSL 使用 Docker，先建置 ROS Noetic 容器映像（原生 Ubuntu 20.04 + ROS Noetic 可略過此步）
docker build --build-arg USERNAME="$USER" --build-arg USER_UID="$(id -u)" --build-arg USER_GID="$(id -g)" \
  -t surgicai-ros-noetic:latest ros-sim

# 3. 執行 10 回合 Headless 公平五階段評估
#    - 原生 Ubuntu 20.04 + ROS Noetic 會自動偵測免 Docker 執行（亦可加 --no-docker）
#    - 加 --gui 可開 3D 視窗；若 AMBF 不在 ~/ambf，可設 AMBF_DIR=/path/to/ambf
#    - 支援預設情境：natural / handoff / bias_phys / bias_norm / compound_static / compound_flip / measured
./ros-sim/run-fair-multistage-suite.sh natural --episodes 10
```

---

## 前期專題程式（皆位於 `RL/`）

| 內容 | 檔案 |
|---|---|
| 殘差策略環境與訓練 | `Insert_residual_env.py`、`RL_training_online_residual.py` |
| CEM 校準殘差輸出（單一偏差／多偏差） | `evolve_residual_postprocess.py`、`evolve_residual_postprocess_multibias.py` |
| 依已知方向選擇校正參數的評估 | `eval_direction_conditioned_cem.py` |
| 在線偏差方向估計（指令篩選、序列判斷、持續更新） | `eval_estimated_direction_cem.py`、`eval_estimated_direction_v2.py` |
| 偏差下的穩健性評估 | `robustness_angle_bias_eval.py`、`robustness_eval_residual.py`、`eval_mixed_bias.py` |
| BC-only 對照 | `train_residual_bc_only.py` |
| 繪圖與分析 | `plot_estimated_direction.py`、`analyze_residual_trajectory.py` |
| CEM 搜尋結果 | `evolution_results/` |
| 實驗執行腳本 | `run_est_dir_*.sh`、`run_v2_*.sh`、`run_direction_conditioned_*.sh` |

方向估計的方法、對照組與執行順序詳見 [`RL/EXPERIMENT_estimated_direction.md`](RL/EXPERIMENT_estimated_direction.md)。

## 環境

WSL Ubuntu 20.04、ROS Noetic、AMBF，其餘依賴與 SurgicAI 相同，安裝方式見下方原專案說明。AMBF 一次只能執行一個模擬，實驗腳本請依序執行。

---

*以下為 SurgicAI 原專案說明。*

# A Fine-grained Platform for Data Collection and Benchmarking in Surgical Policy Learning

## Prerequiste
This section introduces the necessary configuration you need.
### System Requirement
![Ubuntu](https://img.shields.io/badge/Ubuntu-20.04-orange?style=flat-square&logo=ubuntu) ![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29.1-blue?style=flat-square&logo=github) ![Stable Baselines3](https://img.shields.io/badge/Stable_Baselines3-2.2.1-green?style=flat-square&logo=python) ![ROS Noetic](https://img.shields.io/badge/ROS-Noetic-blue?style=flat-square&logo=ros) ![Python](https://img.shields.io/badge/Python-3.8-blue?style=flat-square&logo=python) ![Torch](https://img.shields.io/badge/Torch-2.1.0-red?style=flat-square&logo=pytorch) ![ambf](https://img.shields.io/badge/ambf-2.0-yellow?style=flat-square&logo=github) ![d3rlpy](https://img.shields.io/badge/d3rlpy-2.5.0-purple?style=flat-square&logo=python)

### Installation
* Install the [surgical robotics challenge environment](https://github.com/surgical-robotics-ai/surgical_robotics_challenge) as well as the AMBF and ROS prerequisites in the link. It provides simulation environment for suturing phantom combined with da Vinci surgical system.
```
git clone https://github.com/surgical-robotics-ai/surgical_robotics_challenge
```
* Install Gymnasium: [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) is a branch and updated version of OpenAI Gym. It provides standard API for the communication between the simulated environment and learning algorithms.
```
pip install gymnasium
```

* Configure the [Pytorch](https://pytorch.org/) and [CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) (if equipped with NVIDIA card) based on your hardware.

* Install [Stable Baseline3](https://github.com/DLR-RM/stable-baselines3) (SB3) and [d3rlpy](https://github.com/takuseno/d3rlpy): SB3 and d3rlpy are open-sourced Python libraries providing implementations of state-of-the-art RL algorithms. In this project, they are used to interaction with Gymnasium environment and offering interface for training, evaluating, and testing RL models.
```
pip install stable-baselines3 d3rlpy
```

## RL Training
This section introduce the basic procedure for model training with defined Gymnasium environment.

### Run the SRC Environment
Make sure ROS and SRC is running before moving forward to the following steps. You can simply run the following command or refer to this [link](https://github.com/surgical-robotics-ai/surgical_robotics_challenge) for details.

```
roscore
```
```
~/ambf/bin/lin-x86_64/ambf_simulator --launch_file ~/ambf/surgical_robotics_challenge/launch.yaml -l 0,1,3,4,13,14 -p 200 -t 1 --override_max_comm_freq 120 --override_min_comm_freq 120
```

### Register the Gymnasium Environment
```python
import gymnasium as gym
from stable_baselines3.common.evaluation import evaluate_policy
from Approach_env import SRC_approach
import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from RL_algo.td3_BC import TD3_BC
from RL_algo.DemoHerReplayBuffer import DemoHerReplayBuffer
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.noise import NormalActionNoise
import time
gym.envs.register(id="TD3_HER_BC", entry_point=SRC_approach)
env = gym.make("TD3_HER_BC", render_mode="human",reward_type = "sparse")
```

### Initialize and Train the Model
Here is an example of model with TD3+HER+BC. While you may check [Approach_training_HER.ipynb](./Approach_training_HER.ipynb) for more details.

```python
model = TD3_BC(
    "MultiInputPolicy",
    env,
    replay_buffer_class=DemoHerReplayBuffer,
    policy_kwargs = dict(net_arch=dict(pi=[256, 256, 256], qf=[256, 256, 256])),
    replay_buffer_kwargs=dict(
        demo_transitions=episode_transitions, 
        goal_selection_strategy=goal_selection_strategy,
    ),
    episode_transitions=episode_transitions,
)
checkpoint_callback = CheckpointCallback(save_freq=10000, save_path='./First_version/Model_temp', name_prefix='SRC')
model.learn(total_timesteps=int(1000000), progress_bar=True,callback=checkpoint_callback,)
model.save("SRC")
```

### Load the Model
```python
model_path = "./Model/SRC_10000_steps.zip"
model = TD3_BC.load(model_path,env=env)
model.set_env(env=env)
```

### Test the Model Prediction
```python
obs,info = env.reset()
print(obs)
for i in range(10000):
    action, _state = model.predict(obs, deterministic=True)
    print(action)
    obs, reward, terminated,truncated, info = env.step(action)
    print(info)
    env.render()
    if terminated or truncated:
        obs, info = env.reset()
``` 

### Low-level Training
The command lines above shows you a brief pipeline of how the pipeline works. In order to train a model specifically for a low level policy, you can directly run with the command below:
```python
python3 RL_training_online.py --algorithm "$algorithm" --task_name "$task" --reward_type "$REWARD_TYPE" --total_timesteps "$TOTAL_TIMESTEPS" --save_freq "$SAVE_FREQ" --seed "$SEED" --trans_error "$TRANS_ERROR" --angle_error "$ANGLE_ERROR"
``` 

### Model Evaluation
The command evaluates the success rate, trajectory length, and time steps across five policies with different random seeds.
```python
python3 Model_evaluation.py --algorithm "$algorithm" --task_name "$task" --reward_type "$REWARD_TYPE" --trans_error "$TRANS_ERROR" --angle_error "$ANGLE_ERROR" --eval_seed "$EVAL_SEED"
```

### High-level Training
See in [High_level_HLP.ipynb](./RL/High_level_HLP.ipynb) for more details.

The following video demonstrates the complete suturing procedure by our training policy.

[demo](https://github.com/surgical-robotics-ai/SurgicAI/assets/147576462/1927a1cf-096f-444d-a878-6c0f96b152d4)

Here's some progress demonstrating our pipeline's transition to the latest SRC, focusing on the low-level task: 'Place'.

[New_SRC_demo](https://github.com/user-attachments/assets/faf0d821-2b6c-4524-be26-565dc2f4a600)

If you find our work userful, please cite it as:
```bibtex
@misc{wu2024surgicaifinegrainedplatformdata,
      title={SurgicAI: A Fine-grained Platform for Data Collection and Benchmarking in Surgical Policy Learning}, 
      author={Jin Wu and Haoying Zhou and Peter Kazanzides and Adnan Munawar and Anqi Liu},
      year={2024},
      eprint={2406.13865},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2406.13865}, 
}


