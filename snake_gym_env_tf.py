import gymnasium as gym
import numpy as np
import mujoco
from mujoco import viewer

import tensorflow as tf
from tensorflow import keras

# GPU debug info
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPUs detected: {gpus}")
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"Memory growth enabled. Logical GPUs: {logical_gpus}")
    except RuntimeError as e:
        print(f"Error setting memory growth: {e}")
else:
    print("No GPU detected. Running on CPU.")

class SnakeMuJoCoEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, xml_path="top_scene.xml"):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.actuator_names = [
            "vertical_1", "horizontal_1", "vertical_2", "horizontal_2", "vertical_3", "horizontal_3",
            "vertical_4", "horizontal_4", "vertical_5", "horizontal_5", "vertical_6", "horizontal_6",
            "vertical_7", "horizontal_7"
        ]
        self.n_actuators = len(self.actuator_names)
        self.action_space = gym.spaces.Box(low=-5, high=5, shape=(self.n_actuators,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv + 3
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.viewer = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.data.ctrl[:self.n_actuators] = action
        mujoco.mj_step(self.model, self.data)
        obs = self._get_obs()
        reward = self._compute_reward(obs, action)
        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        base_pos = self.data.xpos[0].copy()
        return np.concatenate([qpos, qvel, base_pos])

    def _compute_reward(self, obs, action):
        base_x = obs[-3]
        reward = base_x
        return reward

    def render(self, mode='human'):
        if self.viewer is None:
            self.viewer = viewer.launch_passive(self.model, self.data)
        # Viewer runs in its own thread

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

def build_model(input_dim, output_dim):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(output_dim, activation='tanh')
    ])
    return model

if __name__ == "__main__":
    env = SnakeMuJoCoEnv()
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    model = build_model(obs_dim, act_dim)
    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    episodes = 100
    steps_per_episode = 500

    for ep in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        for step in range(steps_per_episode):
            obs_input = obs.reshape(1, -1)
            action = model(obs_input).numpy()[0] * env.action_space.high
            next_obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            obs = next_obs
            env.render()
            if terminated or truncated:
                break
        print(f"Episode {ep+1}: Total Reward = {total_reward}")
    env.close()
