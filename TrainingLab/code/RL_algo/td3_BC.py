from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type, TypeVar, Union

import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F

from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import ActionNoise
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy, ContinuousCritic
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update
from stable_baselines3.td3.policies import Actor, CnnPolicy, MlpPolicy, MultiInputPolicy, TD3Policy

SelfTD3 = TypeVar("SelfTD3", bound="TD3_BC")

class TD3_BC(OffPolicyAlgorithm):
    
    policy_aliases: ClassVar[Dict[str, Type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }
    policy: TD3Policy
    actor: Actor
    actor_target: Actor
    critic: ContinuousCritic
    critic_target: ContinuousCritic

    def __init__(
        self,
        policy: Union[str, Type[TD3Policy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        buffer_size: int = 1_000_000,
        learning_starts: int = 100,
        batch_size: int = 100,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: Union[int, Tuple[int, str]] = (1, "episode"),
        gradient_steps: int = -1,
        action_noise: Optional[ActionNoise] = None,
        replay_buffer_class: Optional[Type[ReplayBuffer]] = None,
        replay_buffer_kwargs: Optional[Dict[str, Any]] = None,
        optimize_memory_usage: bool = False,
        policy_delay: int = 2,
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
        episode_transitions = None,
        BC_coeff = 0.5,
        demo_ratio = 0.2,
        Q_filter = False,
        q_filter_start_step: int = 20000,
    ):
        # [cite_start]必須完整傳遞所有參數給父類別 [cite: 532, 1126]
        super().__init__(
            policy,
            env,
            learning_rate,
            buffer_size,
            learning_starts,
            batch_size,
            tau,
            gamma,
            train_freq,
            gradient_steps,
            action_noise=action_noise,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            policy_kwargs=policy_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            sde_support=False,  # <--- 關鍵修復：明確告訴父類別 TD3 不支持 SDE
            optimize_memory_usage=optimize_memory_usage,
            supported_action_spaces=(spaces.Box,), # 明確指定支持的動作空間
            support_multi_env=True,
        )

        self.policy_delay = policy_delay
        self.target_noise_clip = target_noise_clip
        self.target_policy_noise = target_policy_noise
        
        # 參數儲存
        self.q_filter_start_step = q_filter_start_step
        
        if episode_transitions is not None:
            self.BC_coeff = BC_coeff 
            self.demo_ratio = demo_ratio
            self.Q_filter = Q_filter
            # 延後處理數據以確保 device 已設定
            self.episode_transitions_data = episode_transitions

        if _init_setup_model:
            self._setup_model()

        self.device = th.device("cuda" if th.cuda.is_available() else "cpu")

    def preprocess_demo_data(self, episode_transitions):
        demo_data = {
            "actions": th.tensor([trans["action"] for trans in episode_transitions], dtype=th.float32, device=self.device),
            "observations": {key: [] for key in episode_transitions[0]["obs"].keys()}
        }
        
        for key in demo_data["observations"].keys():
            demo_data["observations"][key] = th.tensor([trans["obs"][key] for trans in episode_transitions], dtype=th.float32, device=self.device)

        return demo_data
    
    def q_filter(self,critic, obs, actor_actions, demo_actions):
        q_actor = critic.q1_forward(obs, actor_actions)
        q_demo = critic.q1_forward(obs, demo_actions)
        return q_demo > q_actor

    def _setup_model(self) -> None:
        super()._setup_model()
        self._create_aliases()
        # 延後處理數據：確保在 setup_model 之後 device 已經正確初始化
        if hasattr(self, "episode_transitions_data"):
            self.demo_data = self.preprocess_demo_data(self.episode_transitions_data)
        
        # Running mean and running var
        self.actor_batch_norm_stats = get_parameters_by_name(self.actor, ["running_"])
        self.critic_batch_norm_stats = get_parameters_by_name(self.critic, ["running_"])
        self.actor_batch_norm_stats_target = get_parameters_by_name(self.actor_target, ["running_"])
        self.critic_batch_norm_stats_target = get_parameters_by_name(self.critic_target, ["running_"])

    def _create_aliases(self) -> None:
        self.actor = self.policy.actor
        self.actor_target = self.policy.actor_target
        self.critic = self.policy.critic
        self.critic_target = self.policy.critic_target

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)

        # Update learning rate according to lr schedule
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])

        actor_losses, critic_losses, bc_losses = [], [], []

        for _ in range(gradient_steps):
            self._n_updates += 1
            
            # 修改: 添加对 demo_ratio 的检查
            if self.demo_ratio < 1.0:
                replay_data = self.replay_buffer.sample(int((1-self.demo_ratio)*batch_size), env=self._vec_normalize_env)
            else:
                replay_data = None

            # 修改: 只有在有回放数据时才执行这部分代码
            if replay_data is not None:
                with th.no_grad():
                    # Select action according to policy and add clipped noise
                    noise = replay_data.actions.clone().data.normal_(0, self.target_policy_noise)
                    noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
                    next_actions = (self.actor_target(replay_data.next_observations) + noise).clamp(-1, 1)

                    # Compute the next Q-values: min over all critics targets
                    next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                    next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                    target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

                # Get current Q-values estimates for each critic network
                current_q_values = self.critic(replay_data.observations, replay_data.actions)

                # Compute critic loss
                critic_loss = sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
                assert isinstance(critic_loss, th.Tensor)
                critic_losses.append(critic_loss.item())

                # Optimize the critics
                self.critic.optimizer.zero_grad()
                critic_loss.backward()
                self.critic.optimizer.step()

            demo_batch_size = int(self.demo_ratio*batch_size)
            demo_indices = th.randint(0, self.demo_data['actions'].size(0), (demo_batch_size,))
            demo_actions = self.demo_data['actions'][demo_indices]
            demo_obs = {key: self.demo_data['observations'][key][demo_indices] for key in self.demo_data['observations'].keys()}

            # Delayed policy updates
            if self._n_updates % self.policy_delay == 0:
                # 預測動作
                predicted_actions = self.actor(demo_obs)

                # --- 修改：智能 Q-filter 開關 ---
                # 只有當 (1) 設定開啟 Q_filter 且 (2) 訓練步數超過設定閾值 時，才啟用過濾
                use_q_filter = self.Q_filter and (self.num_timesteps > self.q_filter_start_step)
                
                if not use_q_filter:
                    # 初期：強制模仿 (Hard BC)，不讓 Critic 誤導 Actor
                    bc_loss = F.mse_loss(predicted_actions, demo_actions)
                else:
                    # 後期：啟用 Q-filter，只模仿比 Actor 更好的專家動作 [cite: 1190]
                    q_filter_mask = self.q_filter(self.critic, demo_obs, predicted_actions, demo_actions).squeeze()
                    if q_filter_mask.any():
                        bc_loss = F.mse_loss(predicted_actions[q_filter_mask], demo_actions[q_filter_mask])
                    else:
                        bc_loss = th.tensor(0.0, device=self.device)

                bc_losses.append(bc_loss.item())

                if replay_data is not None:
                    rl_loss = -self.critic.q1_forward(replay_data.observations, self.actor(replay_data.observations)).mean()
                else:
                    rl_loss = th.tensor(0.0, device=self.device)
                
                actor_loss = self.BC_coeff * bc_loss + (1 - self.BC_coeff) * rl_loss
                actor_losses.append(actor_loss.item())

                # Optimize Actor
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()

                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
                polyak_update(self.critic_batch_norm_stats, self.critic_batch_norm_stats_target, 1.0)
                polyak_update(self.actor_batch_norm_stats, self.actor_batch_norm_stats_target, 1.0)
        
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if len(actor_losses) > 0:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))

        # changed
        if len(bc_losses) > 0:
            self.logger.record("train/bc_loss", np.mean(bc_losses))

    def learn(
        self: SelfTD3,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 4,
        tb_log_name: str = "TD3",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfTD3:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + ["actor", "critic", "actor_target", "critic_target"]  # noqa: RUF005

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "actor.optimizer", "critic.optimizer"]
        return state_dicts, []

    