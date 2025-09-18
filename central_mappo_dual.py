"""
MAPPO Training for Central Line
Separated implementation matching Jubilee Line structure
Handles both peak and off-peak scenarios with NUMBAT data support
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import time
import os
import gc
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
from collections import deque
import sys
from io import StringIO
import pickle
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional

# Import the base Central Line environment
from central import CentralLine

# ====================== MARL ENVIRONMENT WRAPPER ======================

class MARLCentralLine(CentralLine):
    """Central Line environment wrapper for MARL training"""
    
    def __init__(self, **kwargs):
        # Force MARL configuration
        kwargs['n_agents'] = kwargs.get('n_agents', 25)
        kwargs['enable_passengers'] = kwargs.get('enable_passengers', True)
        kwargs['debug_mode'] = False
        
        super().__init__(**kwargs)
        
        # Set grid dimensions from parent environment
        self._setup_dimensions()
        
        # MARL-specific parameters
        self.target_headway = 180  # 3 minutes at 5 sec/step
        self.n_agents = 25
        
    def _setup_dimensions(self):
        """Setup grid dimensions from parent environment"""
        # Try multiple ways to get dimensions
        self.width = None
        self.height = None
        
        if hasattr(self, 'env'):
            if hasattr(self.env, 'width'):
                self.width = self.env.width
                self.height = self.env.height
            elif hasattr(self.env, 'rail'):
                if hasattr(self.env.rail, 'width'):
                    self.width = self.env.rail.width
                    self.height = self.env.rail.height
                elif hasattr(self.env.rail, 'grid'):
                    self.height, self.width = self.env.rail.grid.shape
        
        # Fallback to Central Line defaults
        if self.width is None:
            self.width = self.main_end + 100 if hasattr(self, 'main_end') else 3500
        if self.height is None:
            self.height = 10
        
        # Store track positions
        self.main_line_y = getattr(self, 'eastbound_y', 3)
        self.branch_line_y = getattr(self, 'westbound_y', 6)
    
    def get_state_vector(self, agent_id: int) -> np.ndarray:
        """Extract state features for MARL agent"""
        agent = self.env.agents[agent_id]
        
        # Initialize state components
        state_components = []
        
        # 1. Position features (normalized)
        if agent.position:
            x_norm = agent.position[1] / self.width
            y_norm = agent.position[0] / self.height
            on_main = float(agent.position[0] == self.main_line_y)
        else:
            x_norm = y_norm = 0
            on_main = 1.0
        
        state_components.extend([x_norm, y_norm, on_main])
        
        # 2. Station and location features
        at_station = float(self.agent_at_station.get(agent_id, False))
        near_terminal = 0
        near_junction = 0
        
        if agent.position:
            # Terminal proximity
            if agent.position[1] < 150 or agent.position[1] > self.width - 150:
                near_terminal = 1
            # Junction proximity (North Acton)
            if hasattr(self, 'north_acton_main_x'):
                if abs(agent.position[1] - self.north_acton_main_x) < 100:
                    near_junction = 1
        
        state_components.extend([at_station, near_terminal, near_junction])
        
        # 3. Service and direction
        service_type = self.agent_service_type.get(agent_id, 'main')
        is_ealing = float(service_type == 'ealing')
        direction = float(self.agent_direction_on_line.get(agent_id, 1) == 1)
        
        state_components.extend([is_ealing, direction])
        
        # 4. Operational state
        dwell_remaining = self.agent_dwell_times.get(agent_id, 0) / 40
        loops_norm = self.agent_loop_count.get(agent_id, 0) / 10
        
        state_components.extend([dwell_remaining, loops_norm])
        
        # 5. Time features
        if hasattr(self.passenger_model, 'get_current_time'):
            hour, _, _ = self.passenger_model.get_current_time()
            is_peak = float(7 <= hour <= 9 or 17 <= hour <= 19)
            time_of_day = hour / 24
        else:
            is_peak = 0
            time_of_day = self.env._elapsed_steps / 17280
        
        state_components.extend([is_peak, time_of_day])
        
        # 6. Local congestion
        local_trains = 0
        if agent.position:
            for other_id, other_agent in enumerate(self.env.agents):
                if other_id != agent_id and other_agent.position:
                    if abs(agent.position[1] - other_agent.position[1]) < 150:
                        local_trains += 1
        congestion = min(local_trains / 5, 1.0)
        
        state_components.append(congestion)
        
        # 7. Passenger metrics
        train_load = 0
        platform_waiting = 0
        
        if self.enable_passengers and self.passenger_model:
            if hasattr(self.passenger_model, 'train_loads'):
                load = self.passenger_model.train_loads.get(agent_id)
                train_load = load.occupancy if load else 0
            
            if at_station and hasattr(self, 'agent_station_names'):
                station_name = self.agent_station_names.get(agent_id)
                if station_name and hasattr(self.passenger_model, 'platforms'):
                    dir_str = "eastbound" if direction else "westbound"
                    platform_key = f"{station_name}_{dir_str}"
                    platform = self.passenger_model.platforms.get(platform_key)
                    platform_waiting = len(platform.waiting_passengers) / 100 if platform else 0
        
        state_components.extend([train_load, platform_waiting])
        
        return np.array(state_components, dtype=np.float32)
    
    def calculate_headway_to_next_train(self, agent_id: int) -> float:
        """Calculate headway to next train ahead"""
        agent = self.env.agents[agent_id]
        if not agent.position:
            return self.target_headway
        
        min_distance = float('inf')
        agent_x = agent.position[1]
        agent_y = agent.position[0]
        agent_dir = self.agent_direction_on_line.get(agent_id, 1)
        
        for other_id, other_agent in enumerate(self.env.agents):
            if other_id == agent_id or not other_agent.position:
                continue
            
            # Same track only
            if other_agent.position[0] != agent_y:
                continue
            
            # Check if ahead in direction of travel
            if agent_dir == 1 and other_agent.position[1] > agent_x:
                distance = other_agent.position[1] - agent_x
                min_distance = min(min_distance, distance)
            elif agent_dir == -1 and other_agent.position[1] < agent_x:
                distance = agent_x - other_agent.position[1]
                min_distance = min(min_distance, distance)
        
        return min_distance if min_distance != float('inf') else self.target_headway
    
    def get_actions(self):
        """Generate baseline actions for all agents"""
        actions = {}
        for agent_id in range(self.n_agents):
            actions[agent_id] = 1  # Default normal speed
            
            # Stop if dwelling at station
            if self.agent_at_station.get(agent_id, False):
                if self.agent_dwell_times.get(agent_id, 0) > 0:
                    actions[agent_id] = 3  # Stop/wait
        
        return actions
    
    def step_batch(self, action_dict: Dict[int, int]):
        """Execute batch step with MARL actions"""
        # Get baseline actions
        if hasattr(super(), 'get_actions'):
            base_actions = super().get_actions()
        else:
            base_actions = self.get_actions()
        
        # Override with MARL actions
        for agent_id, action in action_dict.items():
            if action in [0, 1, 2]:  # Valid speed actions
                base_actions[agent_id] = action
        
        # Store actions for parent step
        self._marl_actions = base_actions
        
        # Temporarily override get_actions
        old_get_actions = getattr(self, 'get_actions', None)
        self.get_actions = lambda: self._marl_actions
        
        # Execute step
        obs, rewards, dones, info = self.step()
        
        # Restore original get_actions
        if old_get_actions:
            self.get_actions = old_get_actions
        
        # Return with placeholder rewards (trainer will calculate actual rewards)
        marl_rewards = {i: 0 for i in range(self.n_agents)}
        
        return obs, marl_rewards, dones, info

# ====================== NEURAL NETWORK ======================

class CentralLineAttentionNetwork(nn.Module):
    """Attention network for Central Line with junction awareness"""
    
    def __init__(self, state_dim: int = 15, hidden_dim: int = 128, action_dim: int = 3):
        super().__init__()
        
        # Feature extraction
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        
        # Junction-specific processing
        self.junction_processor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim)
        )
        
        # Output heads
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        # Feature extraction
        h = torch.relu(self.ln1(self.fc1(x)))
        h = torch.relu(self.ln2(self.fc2(h)))
        
        # Junction processing (feature index 5 is near_junction)
        if x.dim() == 2 and x.shape[1] > 5:
            junction_mask = x[:, 5] > 0.5
            if junction_mask.any():
                h_junction = h.clone()
                h_junction[junction_mask] = self.junction_processor(h[junction_mask])
                h = h_junction
        
        # Self-attention
        if h.dim() == 2:
            h = h.unsqueeze(0)
        h_attended, _ = self.attention(h, h, h)
        if h_attended.dim() == 3:
            h_attended = h_attended.squeeze(0)
        
        # Generate outputs
        logits = self.policy_head(h_attended)
        values = self.value_head(h_attended)
        
        return logits, values

# ====================== MAPPO TRAINER ======================

class CentralMAPPOTrainer:
    """MAPPO trainer for Central Line scenarios"""
    
    def __init__(self, scenario: str = 'peak', episodes: int = 30,
                 batch_rollouts: int = 2, numbat_pickle: Optional[str] = None):
        self.scenario = scenario
        self.episodes = episodes
        self.batch_rollouts = batch_rollouts
        
        # Auto-detect NUMBAT data
        if numbat_pickle is None:
            if os.path.exists('preprocessed/central_friday.pkl'):
                self.numbat_pickle = 'preprocessed/central_friday.pkl'
                print(f"✓ Found NUMBAT data: {self.numbat_pickle}")
            else:
                print("⚠ No NUMBAT data found, using synthetic model")
                self.numbat_pickle = None
        else:
            self.numbat_pickle = numbat_pickle
        
        # Scenario configuration
        self._setup_scenario()
        
        # Create environment
        self.env = self._create_environment()
        
        # Create network and optimizer
        self.policy_net = CentralLineAttentionNetwork(state_dim=15, action_dim=3)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=3e-4)
        
        # PPO parameters
        self.gamma = 0.99
        self.eps_clip = 0.2
        self.k_epochs = 4
        self.minibatch_size = 512
        
        # Tracking
        self.episode_metrics = []
        self.best_metrics = {
            'ejt': float('inf'),
            'wait': float('inf'),
            'headway_var': float('inf'),
            'combined_score': float('inf'),
            'episode': -1
        }
        
        # State management
        self.saved_start_state = None
        self.current_episode = 0
    
    def _setup_scenario(self):
        """Configure scenario-specific settings"""
        if self.scenario == 'peak':
            self.start_hour = 7.5
            self.end_hour = 9.5
            self.scenario_name = "Morning Peak"
            self.ejt_target = 5.0
            self.wait_target = 4.5
        else:  # off_peak
            self.start_hour = 13
            self.end_hour = 15
            self.scenario_name = "Off-Peak"
            self.ejt_target = 3.5
            self.wait_target = 3.0
        
        self.duration_hours = self.end_hour - self.start_hour
        self.episode_length = int(self.duration_hours * 720)
        self.start_step = int((self.start_hour - 5) * 720)
        
        # Print configuration
        print("\n" + "="*70)
        print(" " * 15 + "CENTRAL LINE MAPPO TRAINING")
        print(" " * 20 + f"{self.scenario_name}")
        print("="*70)
        print(f"Time Period:     {self.start_hour:.1f}:00 - {self.end_hour:.1f}:00")
        print(f"Episodes:        {self.episodes}")
        print(f"Batch Rollouts:  {self.batch_rollouts}")
        print(f"Agents:          25 trains")
        print(f"EJT Target:      < {self.ejt_target} min")
        print(f"Wait Target:     < {self.wait_target} min")
        
        if self.numbat_pickle:
            print(f"Passenger Model: NUMBAT (TfL data)")
            print(f"  File:          {self.numbat_pickle}")
            print(f"  Scale:         50%")
        else:
            print(f"Passenger Model: Synthetic")
        print("="*70 + "\n")
    
    def _create_environment(self):
        """Create MARL-wrapped Central Line environment"""
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        env = MARLCentralLine(
            n_agents=25,
            enable_passengers=True,
            passenger_model_type='numbat' if self.numbat_pickle else 'synthetic',
            numbat_pickle=self.numbat_pickle,
            seconds_per_step=5,
            passenger_scale=0.5,
            debug_mode=False
        )
        
        sys.stdout = old_stdout
        
        # Override reward function
        self._setup_reward_function(env)
        
        return env
    
    def _setup_reward_function(self, env):
        """Setup custom reward function for Central Line"""
        def get_reward(agent_id):
            reward = 1.0  # Base reward
            
            # Passenger service metrics
            if env.current_metrics:
                m = env.current_metrics
                
                # EJT component
                ejt_ratio = m.excess_journey_time / self.ejt_target
                if ejt_ratio <= 0.8:
                    reward += 5.0
                elif ejt_ratio <= 1.0:
                    reward += 3.0 * (1.0 - ejt_ratio) + 2.0
                elif ejt_ratio <= 1.5:
                    reward -= (m.excess_journey_time - self.ejt_target) / self.ejt_target
                else:
                    reward -= 2.0 * min((ejt_ratio - 1.0), 3.0)
                
                # Wait time component
                wait_ratio = m.platform_wait_time / self.wait_target
                if wait_ratio <= 0.8:
                    reward += 5.0
                elif wait_ratio <= 1.0:
                    reward += 3.0 * (1.0 - wait_ratio) + 2.0
                elif wait_ratio <= 1.5:
                    reward -= (m.platform_wait_time - self.wait_target) / self.wait_target
                else:
                    reward -= 2.0 * min((wait_ratio - 1.0), 3.0)
                
                # Headway variance
                if m.headway_variance < 15:
                    reward += 2.0
                elif m.headway_variance < 25:
                    reward += 1.0
                elif m.headway_variance >= 35:
                    reward -= min((m.headway_variance - 35) / 10, 3.0)
            
            # Junction coordination (North Acton)
            if hasattr(env, 'north_acton_main_x'):
                agent = env.env.agents[agent_id]
                if agent.position and abs(agent.position[1] - env.north_acton_main_x) < 100:
                    actual_headway = env.calculate_headway_to_next_train(agent_id)
                    if 0.8 * env.target_headway <= actual_headway <= 1.2 * env.target_headway:
                        reward += 3.0
                    else:
                        reward -= 2.0
            
            # Local spacing at stations
            if env.agent_at_station.get(agent_id, False):
                actual_headway = env.calculate_headway_to_next_train(agent_id)
                target = env.target_headway
                if target > 0:
                    deviation_ratio = abs(actual_headway - target) / target
                    if deviation_ratio < 0.3:
                        reward += 1.5
                    elif deviation_ratio < 0.5:
                        reward += 0.5
                    else:
                        reward -= min(deviation_ratio, 2.0)
            
            # Operational penalties
            if hasattr(env, 'collision_prevention') and env.collision_prevention:
                if agent_id in env.collision_prevention.get_stuck_trains():
                    reward -= 5.0
            
            # Occupancy management
            if env.enable_passengers and hasattr(env.passenger_model, 'train_loads'):
                train_load = env.passenger_model.train_loads.get(agent_id)
                if train_load:
                    if train_load.occupancy > 0.95:
                        reward -= 2.0 * (train_load.occupancy - 0.95) * 20
                    elif train_load.occupancy < 0.2 and self.scenario == 'peak':
                        reward -= 0.3
            
            # Progress bonus
            loops = env.agent_loop_count.get(agent_id, 0)
            expected_loops = env.env._elapsed_steps / (35 * 60) if hasattr(env.env, '_elapsed_steps') else 1
            if loops > 0 and expected_loops > 0:
                reward += 0.3 * min(loops / expected_loops, 2.0)
            
            return np.clip(reward, -15.0, 15.0)
        
        env.get_reward = get_reward
        
        # Suppress step output
        original_step = env.step
        def quiet_step(*args, **kwargs):
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            result = original_step(*args, **kwargs)
            sys.stdout = old_stdout
            return result
        env.step = quiet_step
    
    def save_checkpoint(self, episode: int):
        """Save training checkpoint"""
        os.makedirs('checkpoints', exist_ok=True)
        
        checkpoint = {
            'episode': episode,
            'model_state': self.policy_net.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'metrics': self.episode_metrics,
            'best_metrics': self.best_metrics,
            'scenario': self.scenario
        }
        
        filename = f'checkpoints/central_{self.scenario}_ep{episode}.pt'
        torch.save(checkpoint, filename)
        print(f"  💾 Checkpoint saved: {filename}")
        
        return filename
    
    def load_checkpoint(self, filepath: str):
        """Load training checkpoint"""
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath)
            self.policy_net.load_state_dict(checkpoint['model_state'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state'])
            print(f"✓ Loaded checkpoint: {filepath}")
            return True
        return False
    
    def save_start_state(self):
        """Save environment state at scenario start time"""
        print(f"📍 Setting up {self.start_hour:.1f}:00 checkpoint...", end=' ', flush=True)
        
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        obs, info = self.env.reset()
        for _ in range(self.start_step):
            self.env.step()
        
        sys.stdout = old_stdout
        
        self.saved_start_state = {
            'agent_positions': [a.position for a in self.env.env.agents],
            'agent_directions': [a.direction for a in self.env.env.agents],
            'agent_states': [a.state for a in self.env.env.agents],
            'elapsed_steps': self.env.env._elapsed_steps,
            'loop_counts': dict(self.env.agent_loop_count),
            'service_types': dict(self.env.agent_service_type)
        }
        
        print("✓ Ready")
    
    def restore_start_state(self):
        """Restore environment to scenario start state"""
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        obs, info = self.env.reset()
        
        if self.saved_start_state:
            for i, agent in enumerate(self.env.env.agents):
                agent.position = self.saved_start_state['agent_positions'][i]
                agent.direction = self.saved_start_state['agent_directions'][i]
                agent.state = self.saved_start_state['agent_states'][i]
            
            self.env.env._elapsed_steps = self.saved_start_state['elapsed_steps']
            self.env.agent_loop_count = dict(self.saved_start_state['loop_counts'])
            self.env.agent_service_type = dict(self.saved_start_state['service_types'])
        
        sys.stdout = old_stdout
        
        # Clear passenger data
        if hasattr(self.env, 'passenger_model') and self.env.passenger_model:
            if hasattr(self.env.passenger_model, 'completed_journeys'):
                self.env.passenger_model.completed_journeys = []
    
    def collect_trajectory(self, show_progress: bool = False):
        """Collect single trajectory"""
        self.restore_start_state()
        
        states_batch = []
        actions_batch = []
        rewards_batch = []
        log_probs_batch = []
        values_batch = []
        dones_batch = []
        
        episode_rewards = {i: 0 for i in range(25)}
        
        for step in range(self.episode_length):
            # Get states
            states = [self.env.get_state_vector(i) for i in range(25)]
            states_tensor = torch.FloatTensor(states)
            
            # Get actions from policy
            with torch.no_grad():
                logits, values = self.policy_net(states_tensor)
                probs = torch.softmax(logits, dim=-1)
                dist = Categorical(probs)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
            
            # Step environment
            action_dict = {i: actions[i].item() for i in range(25)}
            obs, _, dones, info = self.env.step_batch(action_dict)
            
            # Calculate rewards
            rewards = {i: self.env.get_reward(i) for i in range(25)}
            
            # Store data
            states_batch.append(states)
            actions_batch.append(actions.numpy())
            rewards_batch.append([rewards[i] for i in range(25)])
            log_probs_batch.append(log_probs.numpy())
            values_batch.append(values.squeeze().numpy())
            dones_batch.append([dones.get(i, False) for i in range(25)])
            
            for i in range(25):
                episode_rewards[i] += rewards[i]
            
            # Progress display
            if show_progress and step % 360 == 0:  # Every 30 min
                if hasattr(self.env.passenger_model, 'get_current_time'):
                    hour, minute, _ = self.env.passenger_model.get_current_time()
                    if self.env.current_metrics:
                        m = self.env.current_metrics
                        print(f"    [{hour:02d}:{minute:02d}] "
                              f"EJT: {m.excess_journey_time:.2f}m | "
                              f"Wait: {m.platform_wait_time:.2f}m | "
                              f"Headway σ²: {m.headway_variance:.1f}")
        
        return {
            'states': np.array(states_batch),
            'actions': np.array(actions_batch),
            'rewards': np.array(rewards_batch),
            'log_probs': np.array(log_probs_batch),
            'values': np.array(values_batch),
            'dones': np.array(dones_batch),
            'episode_rewards': episode_rewards,
            'metrics': self.env.current_metrics
        }
    
    def update_policy(self, trajectories):
        """PPO policy update"""
        states = trajectories['states'].reshape(-1, 15)
        actions = trajectories['actions'].reshape(-1)
        old_log_probs = trajectories['log_probs'].reshape(-1)
        
        # Compute GAE
        advantages_list = []
        returns_list = []
        
        for agent_id in range(25):
            agent_rewards = trajectories['rewards'][:, agent_id]
            agent_values = trajectories['values'][:, agent_id]
            agent_dones = trajectories['dones'][:, agent_id]
            
            advantages = []
            gae = 0
            for t in reversed(range(len(agent_rewards))):
                next_value = 0 if t == len(agent_rewards) - 1 else agent_values[t + 1]
                delta = agent_rewards[t] + self.gamma * next_value * (1 - agent_dones[t]) - agent_values[t]
                gae = delta + self.gamma * 0.95 * (1 - agent_dones[t]) * gae
                advantages.insert(0, gae)
            
            advantages = np.array(advantages)
            returns = advantages + agent_values
            
            advantages_list.append(advantages)
            returns_list.append(returns)
        
        advantages = np.array(advantages_list).T.reshape(-1)
        returns = np.array(returns_list).T.reshape(-1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states_t = torch.FloatTensor(states)
        actions_t = torch.LongTensor(actions)
        old_log_probs_t = torch.FloatTensor(old_log_probs)
        returns_t = torch.FloatTensor(returns)
        advantages_t = torch.FloatTensor(advantages)
        
        # PPO update
        dataset_size = len(states_t)
        for _ in range(self.k_epochs):
            indices = np.random.permutation(dataset_size)
            
            for start in range(0, dataset_size, self.minibatch_size):
                end = min(start + self.minibatch_size, dataset_size)
                batch_idx = indices[start:end]
                
                batch_states = states_t[batch_idx]
                batch_actions = actions_t[batch_idx]
                batch_old_log_probs = old_log_probs_t[batch_idx]
                batch_returns = returns_t[batch_idx]
                batch_advantages = advantages_t[batch_idx]
                
                logits, values = self.policy_net(batch_states)
                dist = Categorical(torch.softmax(logits, dim=-1))
                new_log_probs = dist.log_prob(batch_actions)
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages
                
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * (batch_returns - values.squeeze()).pow(2).mean()
                
                loss = policy_loss + value_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
                self.optimizer.step()
    
    def train(self):
        """Main training loop"""
        print(f"🚂 Starting training...\n")
        
        if self.saved_start_state is None:
            self.save_start_state()
        
        for episode in range(self.episodes):
            self.current_episode = episode + 1
            start_time = time.time()
            
            print(f"Episode {episode + 1}/{self.episodes}")
            print(f"  Collecting {self.batch_rollouts} rollouts...")
            
            # Collect trajectories
            all_trajectories = []
            for rollout in range(self.batch_rollouts):
                print(f"    Rollout {rollout + 1}/{self.batch_rollouts}")
                traj = self.collect_trajectory(show_progress=(rollout == 0))
                all_trajectories.append(traj)
                
                if traj['metrics']:
                    m = traj['metrics']
                    print(f"      EJT: {m.excess_journey_time:.2f}m | "
                          f"Wait: {m.platform_wait_time:.2f}m | "
                          f"Headway: {m.headway_variance:.1f}")
            
            # Combine trajectories
            combined = {
                'states': np.concatenate([t['states'] for t in all_trajectories]),
                'actions': np.concatenate([t['actions'] for t in all_trajectories]),
                'rewards': np.concatenate([t['rewards'] for t in all_trajectories]),
                'log_probs': np.concatenate([t['log_probs'] for t in all_trajectories]),
                'values': np.concatenate([t['values'] for t in all_trajectories]),
                'dones': np.concatenate([t['dones'] for t in all_trajectories]),
                'metrics': all_trajectories[-1]['metrics']
            }
            
            # Update policy
            self.update_policy(combined)
            
            # Track metrics
            elapsed = time.time() - start_time
            avg_reward = np.mean([np.mean(list(t['episode_rewards'].values())) 
                                 for t in all_trajectories])
            
            if combined['metrics']:
                m = combined['metrics']
                
                # Check if best
                score = m.excess_journey_time + m.platform_wait_time + m.headway_variance / 10
                is_best = score < self.best_metrics['combined_score']
                
                if is_best:
                    self.best_metrics = {
                        'ejt': m.excess_journey_time,
                        'wait': m.platform_wait_time,
                        'headway_var': m.headway_variance,
                        'combined_score': score,
                        'episode': episode + 1
                    }
                    
                    # Save best model
                    os.makedirs('checkpoints', exist_ok=True)
                    torch.save({
                        'model_state': self.policy_net.state_dict(),
                        'metrics': self.best_metrics
                    }, f'checkpoints/best_central_{self.scenario}.pt')
                
                # Print results
                print(f"\n  Results:")
                print(f"    Combined Score: {score:.2f} {'⭐ NEW BEST' if is_best else ''}")
                print(f"    EJT:  {m.excess_journey_time:.2f}m (target < {self.ejt_target})")
                print(f"    Wait: {m.platform_wait_time:.2f}m (target < {self.wait_target})")
                print(f"    Headway Variance: {m.headway_variance:.1f}")
                print(f"    Average Reward: {avg_reward:.1f}")
                print(f"    Time: {elapsed:.1f}s")
            
            # Periodic checkpoint
            if (episode + 1) % 10 == 0:
                self.save_checkpoint(episode + 1)
        
        print(f"\n{'='*60}")
        print("Training Complete!")
        print(f"Best Episode: {self.best_metrics['episode']}")
        print(f"Best EJT:     {self.best_metrics['ejt']:.2f} min")
        print(f"Best Wait:    {self.best_metrics['wait']:.2f} min")
        print(f"Best Score:   {self.best_metrics['combined_score']:.2f}")
        print(f"{'='*60}")

        self.create_training_plots()
        self.create_convergence_analysis()
        self.save_metrics_to_csv()

    def create_training_plots(self):
        """Create comprehensive training visualizations"""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        sns.set_style("whitegrid")
        
        # Collect episode data
        episodes = list(range(1, len(self.episode_metrics) + 1))
        ejts = []
        waits = []
        headways = []
        rewards = []
        
        for metric in self.episode_metrics:
            if metric.get('metrics'):
                m = metric['metrics']
                ejts.append(m.excess_journey_time)
                waits.append(m.platform_wait_time)
                headways.append(m.headway_variance)
            else:
                ejts.append(None)
                waits.append(None)
                headways.append(None)
            rewards.append(metric.get('avg_reward', 0))
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. EJT Evolution
        ax1 = axes[0, 0]
        ax1.plot(episodes, ejts, 'b-', linewidth=2, marker='o', markersize=4)
        ax1.axhline(y=self.ejt_target, color='r', linestyle='--', alpha=0.5, 
                    label=f'Target ({self.ejt_target} min)')
        ax1.fill_between(episodes, 0, self.ejt_target, alpha=0.1, color='green')
        if self.best_metrics['episode'] > 0:
            ax1.scatter([self.best_metrics['episode']], [self.best_metrics['ejt']], 
                    color='gold', s=100, zorder=5, label='Best')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Minutes')
        ax1.set_title('Excess Journey Time Evolution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Wait Time Evolution
        ax2 = axes[0, 1]
        ax2.plot(episodes, waits, 'orange', linewidth=2, marker='o', markersize=4)
        ax2.axhline(y=self.wait_target, color='r', linestyle='--', alpha=0.5,
                    label=f'Target ({self.wait_target} min)')
        ax2.fill_between(episodes, 0, self.wait_target, alpha=0.1, color='green')
        if self.best_metrics['episode'] > 0:
            ax2.scatter([self.best_metrics['episode']], [self.best_metrics['wait']], 
                    color='gold', s=100, zorder=5, label='Best')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Minutes')
        ax2.set_title('Platform Wait Time Evolution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Headway Variance
        ax3 = axes[0, 2]
        ax3.plot(episodes, headways, 'purple', linewidth=2, marker='o', markersize=4)
        ax3.axhline(y=25, color='r', linestyle='--', alpha=0.5, label='Target (< 25)')
        ax3.fill_between(episodes, 0, 25, alpha=0.1, color='green')
        if self.best_metrics['episode'] > 0:
            ax3.scatter([self.best_metrics['episode']], [self.best_metrics['headway_var']], 
                    color='gold', s=100, zorder=5, label='Best')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Variance')
        ax3.set_title('Headway Regularity')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Learning Curve (Rewards)
        ax4 = axes[1, 0]
        ax4.plot(episodes, rewards, 'g-', linewidth=2, marker='o', markersize=4)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Average Reward')
        ax4.set_title('Learning Progress')
        ax4.grid(True, alpha=0.3)
        
        # 5. Combined Score
        ax5 = axes[1, 1]
        combined_scores = []
        for e, w, h in zip(ejts, waits, headways):
            if e is not None and w is not None and h is not None:
                score = e + w + h/10
                combined_scores.append(score)
            else:
                combined_scores.append(None)
        
        ax5.plot(episodes, combined_scores, 'darkred', linewidth=2, marker='o', markersize=4)
        if self.best_metrics['episode'] > 0:
            ax5.scatter([self.best_metrics['episode']], [self.best_metrics['combined_score']], 
                    color='gold', s=100, zorder=5, label='Best')
        ax5.set_xlabel('Episode')
        ax5.set_ylabel('Combined Score')
        ax5.set_title('Overall Performance (lower is better)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Target Achievement Summary
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        # Calculate statistics
        final_ejt = ejts[-1] if ejts and ejts[-1] else 0
        final_wait = waits[-1] if waits and waits[-1] else 0
        final_headway = headways[-1] if headways and headways[-1] else 0
        
        # Check target achievement
        ejt_achieved = "✓" if self.best_metrics['ejt'] <= self.ejt_target else "✗"
        wait_achieved = "✓" if self.best_metrics['wait'] <= self.wait_target else "✗"
        headway_achieved = "✓" if self.best_metrics['headway_var'] < 25 else "✗"
        
        summary_text = f"""
        Central Line {self.scenario_name} Results
        
        Best Performance (Episode {self.best_metrics['episode']}):
        • EJT: {self.best_metrics['ejt']:.2f} min {ejt_achieved}
            (target < {self.ejt_target})
        • Wait: {self.best_metrics['wait']:.2f} min {wait_achieved}
            (target < {self.wait_target})
        • Headway σ²: {self.best_metrics['headway_var']:.1f} {headway_achieved}
            (target < 25)
        • Combined: {self.best_metrics['combined_score']:.2f}
        
        Final Performance (Episode {len(episodes)}):
        • EJT: {final_ejt:.2f} min
        • Wait: {final_wait:.2f} min
        • Headway σ²: {final_headway:.1f}
        
        Convergence: Episode {self.best_metrics['episode']}
        Training Time: {len(episodes)} episodes
        """
        
        ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
                fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle(f'Central Line MAPPO Training - {self.scenario_name}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        filename = f'central_{self.scenario}_training_results.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n📊 Saved training plots: {filename}")
        plt.show()
        
        return fig

    def create_convergence_analysis(self):
        """Create detailed convergence analysis plot"""
        import matplotlib.pyplot as plt
        import pandas as pd
        
        episodes = list(range(1, len(self.episode_metrics) + 1))
        
        # Extract metrics
        ejts = []
        waits = []
        scores = []
        
        for metric in self.episode_metrics:
            if metric.get('metrics'):
                m = metric['metrics']
                ejts.append(m.excess_journey_time)
                waits.append(m.platform_wait_time)
                scores.append(m.excess_journey_time + m.platform_wait_time + m.headway_variance/10)
            else:
                ejts.append(None)
                waits.append(None)
                scores.append(None)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 1. Improvement from baseline
        ax1 = axes[0]
        if ejts[0] and waits[0]:
            ejt_improvement = [(ejts[0] - e)/ejts[0] * 100 if e else 0 for e in ejts]
            wait_improvement = [(waits[0] - w)/waits[0] * 100 if w else 0 for w in waits]
            
            ax1.plot(episodes, ejt_improvement, 'b-', label='EJT Improvement', linewidth=2)
            ax1.plot(episodes, wait_improvement, 'orange', label='Wait Improvement', linewidth=2)
            ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
            ax1.set_xlabel('Episode')
            ax1.set_ylabel('Improvement from Start (%)')
            ax1.set_title('Relative Performance Gains')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # 2. Rolling average (smoothed learning)
        ax2 = axes[1]
        if len(scores) > 3:
            df = pd.DataFrame({'score': scores})
            df['rolling_mean'] = df['score'].rolling(window=3, min_periods=1).mean()
            df['rolling_std'] = df['score'].rolling(window=3, min_periods=1).std()
            
            ax2.plot(episodes, scores, 'gray', alpha=0.3, label='Raw')
            ax2.plot(episodes, df['rolling_mean'], 'darkred', linewidth=2, label='3-Episode Average')
            ax2.fill_between(episodes, 
                            df['rolling_mean'] - df['rolling_std'],
                            df['rolling_mean'] + df['rolling_std'],
                            alpha=0.2, color='red')
            ax2.set_xlabel('Episode')
            ax2.set_ylabel('Combined Score')
            ax2.set_title('Learning Stability')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. Target achievement over time
        ax3 = axes[2]
        ejt_met = [1 if e and e <= self.ejt_target else 0 for e in ejts]
        wait_met = [1 if w and w <= self.wait_target else 0 for w in waits]
        both_met = [1 if ejt_met[i] and wait_met[i] else 0 for i in range(len(ejt_met))]
        
        cum_ejt = np.cumsum(ejt_met) / np.arange(1, len(ejt_met) + 1) * 100
        cum_wait = np.cumsum(wait_met) / np.arange(1, len(wait_met) + 1) * 100
        cum_both = np.cumsum(both_met) / np.arange(1, len(both_met) + 1) * 100
        
        ax3.plot(episodes, cum_ejt, 'b-', label='EJT Target Met', linewidth=2)
        ax3.plot(episodes, cum_wait, 'orange', label='Wait Target Met', linewidth=2)
        ax3.plot(episodes, cum_both, 'green', label='Both Targets Met', linewidth=2)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Cumulative Success Rate (%)')
        ax3.set_title('Target Achievement Rate')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.suptitle(f'Central Line Convergence Analysis - {self.scenario_name}', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        filename = f'central_{self.scenario}_convergence.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📈 Saved convergence analysis: {filename}")
        plt.show()
        
        return fig

    def save_metrics_to_csv(self):
        """Save training metrics to CSV for further analysis"""
        import pandas as pd
        
        data = []
        for i, metric in enumerate(self.episode_metrics, 1):
            row = {
                'episode': i,
                'avg_reward': metric.get('avg_reward', 0),
                'time_seconds': metric.get('time', 0)
            }
            
            if metric.get('metrics'):
                m = metric['metrics']
                row.update({
                    'ejt': m.excess_journey_time,
                    'wait': m.platform_wait_time,
                    'headway_variance': m.headway_variance,
                    'avg_occupancy': m.avg_train_occupancy * 100,
                    'peak_occupancy': m.peak_train_occupancy * 100,
                    'combined_score': m.excess_journey_time + m.platform_wait_time + m.headway_variance/10
                })
            
            data.append(row)
        
        df = pd.DataFrame(data)
        filename = f'central_{self.scenario}_metrics.csv'
        df.to_csv(filename, index=False)
        print(f"💾 Saved metrics to: {filename}")
        
        # Print summary statistics
        print("\n📊 Training Summary Statistics:")
        print(df[['ejt', 'wait', 'headway_variance', 'combined_score']].describe())
        
        return df

# ====================== MAIN ======================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Central Line MAPPO Training')
    parser.add_argument('--scenario', choices=['peak', 'off_peak'], default='peak')
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--batch-rollouts', type=int, default=2)
    parser.add_argument('--numbat', type=str, default=None, help='Path to NUMBAT pickle')
    parser.add_argument('--load', type=str, default=None, help='Load checkpoint')
    
    args = parser.parse_args()
    
    trainer = CentralMAPPOTrainer(
        scenario=args.scenario,
        episodes=args.episodes,
        batch_rollouts=args.batch_rollouts,
        numbat_pickle=args.numbat
    )
    
    if args.load:
        trainer.load_checkpoint(args.load)
    
    trainer.train()

if __name__ == "__main__":
    main()