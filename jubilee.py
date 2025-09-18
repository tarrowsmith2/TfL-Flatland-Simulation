"""
Jubilee Line Environment - Multi-agent train simulation with passenger modeling
Based on London Underground Jubilee Line with real TfL NUMBAT passenger data
"""

import numpy as np
import pandas as pd
import os
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict, deque

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", module="flatland")

# Import passenger and time models
from numbat_pickle_model import NUMBATPickleModel
from passenger_classes import Passenger, Platform, TrainLoad
from simulation_time_config import SimulationTimeConfig

# Import Flatland components
from flatland.envs.rail_env import RailEnv, RailEnvActions
from flatland.core.grid.rail_env_grid import RailEnvTransitions
from flatland.envs.rail_grid_transition_map import RailGridTransitionMap
from flatland.envs.observations import GlobalObsForRailEnv
from flatland.envs.malfunction_generators import MalfunctionParameters, ParamMalfunctionGen
from flatland.envs.line_generators import Line
from flatland.envs.step_utils.states import TrainState


# ====================== STATION DATA ======================

JUBILEE_STATIONS = [
    {"name": "Stanmore", "id": "940GZZLUSTM", "zone": 5},
    {"name": "Canons Park", "id": "940GZZLUCPK", "zone": 5},
    {"name": "Queensbury", "id": "940GZZLUQBY", "zone": 4},
    {"name": "Kingsbury", "id": "940GZZLUKBY", "zone": 4},
    {"name": "Wembley Park", "id": "940GZZLUWPK", "zone": 4},
    {"name": "Neasden", "id": "940GZZLUNDS", "zone": 3},
    {"name": "Dollis Hill", "id": "940GZZLUDOH", "zone": 3},
    {"name": "Willesden Green", "id": "940GZZLUWSN", "zone": 2},
    {"name": "Kilburn", "id": "940GZZLUKBN", "zone": 2},
    {"name": "West Hampstead", "id": "940GZZLUWHP", "zone": 2},
    {"name": "Finchley Road", "id": "940GZZLUFYR", "zone": 2},
    {"name": "Swiss Cottage", "id": "940GZZLUSWC", "zone": 2},
    {"name": "St. Johns Wood", "id": "940GZZLUSJW", "zone": 2},
    {"name": "Baker Street", "id": "940GZZLUBST", "zone": 1},
    {"name": "Bond Street", "id": "940GZZLUBND", "zone": 1},
    {"name": "Green Park", "id": "940GZZLUGPK", "zone": 1},
    {"name": "Westminster", "id": "940GZZLUWSM", "zone": 1},
    {"name": "Waterloo", "id": "940GZZLUWLO", "zone": 1},
    {"name": "Southwark", "id": "940GZZLUSWK", "zone": 1},
    {"name": "London Bridge", "id": "940GZZLULNB", "zone": 1},
    {"name": "Bermondsey", "id": "940GZZLUBMY", "zone": 2},
    {"name": "Canada Water", "id": "940GZZLUCWR", "zone": 2},
    {"name": "Canary Wharf", "id": "940GZZLUCYF", "zone": 2},
    {"name": "North Greenwich", "id": "940GZZLUNGW", "zone": 3},
    {"name": "Canning Town", "id": "940GZZLUCGT", "zone": 3},
    {"name": "West Ham", "id": "940GZZLUWHM", "zone": 3},
    {"name": "Stratford", "id": "940GZZLUSTD", "zone": 3}
]

# Major stations for longer dwell times
MAJOR_STATIONS = [
    'Wembley Park', 'Baker Street', 'Westminster', 'Waterloo', 
    'London Bridge', 'Canary Wharf', 'Stratford'
]

# ====================== CONSTANTS ======================

# Layout parameters
TRACK_LENGTH = 200  # Total track length
STATION_SPACING = 7  # Space between stations
PLATFORM_LENGTH = 2  # Platform cells

# Timing parameters
DEFAULT_SECONDS_PER_STEP = 5
TURNAROUND_TIME = 180  # seconds
MAX_DWELL_TIME = 45  # seconds (cap for dwell times)
BASE_JOURNEY_TIME = 90  # seconds between stations

# Train parameters
DEFAULT_N_AGENTS = 30
TRAIN_CAPACITY = 900
MIN_TRAIN_SEPARATION = 3  # cells


# ====================== ACTION DEFINITIONS ======================

class JubileeLineActions:
    """Action definitions for Jubilee Line trains"""
    WAIT = 0
    MOVE_LEFT = 1
    MOVE_RIGHT = 2
    SLOW_FORWARD = 3
    FAST_FORWARD = 4
    STOP_AT_STATION = 5


# ====================== COLLISION PREVENTION ======================

class CollisionPrevention:
    """Manages collision prevention between trains"""
    
    def __init__(self, env, min_separation: int = MIN_TRAIN_SEPARATION):
        self.env = env
        self.min_separation = min_separation
        self.stuck_trains = set()
        self.stuck_counters = defaultdict(int)
    
    def is_path_clear(self, agent_id: int, new_position: Tuple[int, int]) -> bool:
        """Check if path is clear for agent movement"""
        for other_id, other_agent in enumerate(self.env.agents):
            if other_id == agent_id or not other_agent.position:
                continue
            
            # Check for direct collision
            if other_agent.position == new_position:
                return False
            
            # Check minimum separation on same track
            if other_agent.position[0] == new_position[0]:  # Same track (y-coord)
                distance = abs(other_agent.position[1] - new_position[1])
                if distance < self.min_separation:
                    return False
        
        return True
    
    def find_safe_actions(self, agent_id: int) -> List[int]:
        """Find all safe actions for an agent"""
        agent = self.env.agents[agent_id]
        if not agent.position:
            return [JubileeLineActions.WAIT]
        
        safe_actions = []
        y, x = agent.position
        
        # Test each potential action
        test_positions = [
            (y, x),  # WAIT
            (y, x - 1),  # LEFT
            (y, x + 1),  # RIGHT
            (y, x + 1),  # SLOW_FORWARD (same as RIGHT for eastbound)
            (y, x + 2),  # FAST_FORWARD
            (y, x)  # STOP_AT_STATION
        ]
        
        for action, test_pos in enumerate(test_positions):
            if action in [JubileeLineActions.WAIT, JubileeLineActions.STOP_AT_STATION]:
                safe_actions.append(action)
            elif self.is_path_clear(agent_id, test_pos):
                safe_actions.append(action)
        
        return safe_actions
    
    def update_stuck_status(self, agent_id: int, is_moving: bool):
        """Update stuck train tracking"""
        if is_moving:
            self.stuck_counters[agent_id] = 0
            self.stuck_trains.discard(agent_id)
        else:
            self.stuck_counters[agent_id] += 1
            if self.stuck_counters[agent_id] > 10:
                self.stuck_trains.add(agent_id)
    
    def get_stuck_trains(self) -> Set[int]:
        """Get set of currently stuck trains"""
        return self.stuck_trains.copy()


# ====================== MAIN ENVIRONMENT ======================

class FixedJubileeLine(RailEnv):
    """
    Fixed Jubilee Line environment with collision prevention and passenger modeling.
    
    Features:
    - 30 trains running on Jubilee Line layout
    - Real TfL NUMBAT passenger data integration
    - Dynamic dwell times based on passenger flow
    - Collision prevention system
    - Performance metrics tracking
    """
    
    def __init__(
        self,
        n_agents: int = DEFAULT_N_AGENTS,
        enable_passengers: bool = True,
        passenger_model_type: str = 'numbat',
        numbat_pickle: Optional[str] = None,
        seconds_per_step: int = DEFAULT_SECONDS_PER_STEP,
        debug_mode: bool = False
    ):
        """
        Initialize Jubilee Line environment.
        
        Args:
            n_agents: Number of trains to simulate
            enable_passengers: Whether to enable passenger modeling
            passenger_model_type: Type of passenger model ('numbat' or 'simple')
            numbat_pickle: Path to NUMBAT pickle file
            seconds_per_step: Simulation seconds per step
            debug_mode: Enable debug output
        """
        self.n_agents = n_agents
        self.enable_passengers = enable_passengers
        self.passenger_model_type = passenger_model_type
        self.numbat_pickle = numbat_pickle
        self.seconds_per_step = seconds_per_step
        self.debug_mode = debug_mode
        
        # Generate track layout
        rail_generator = self._create_track_layout()
        
        # Initialize parent RailEnv
        super().__init__(
            width=TRACK_LENGTH,
            height=4,
            number_of_agents=n_agents,
            rail_generator=rail_generator,
            obs_builder_object=GlobalObsForRailEnv(),
            malfunction_generator=None,
            remove_agents_at_target=False
        )
        
        # Initialize components
        self._initialize_components()
    
    def _create_track_layout(self):
        """Create the Jubilee Line track layout"""
        transitions = RailEnvTransitions()
        cells = []
        
        for _ in range(TRACK_LENGTH):
            # Bidirectional horizontal track
            cells.append(transitions.rotate_transition(
                transitions.get_transition((1, 0, 0, 1), (0, 1, 1, 0)),
                90
            ))
        
        rail_gen = Line(
            cells,
            num_agents_per_line=self.n_agents,
            num_lines=1,
            grid_mode=True
        )
        
        return rail_gen
    
    def _initialize_components(self):
        """Initialize environment components"""
        # Track configuration
        self.eastbound_y = 1
        self.westbound_y = 2
        
        # Station positions
        num_stations = len(JUBILEE_STATIONS)
        self.station_x_positions = [
            int(10 + i * ((TRACK_LENGTH - 20) / (num_stations - 1)))
            for i in range(num_stations)
        ]
        
        # Agent state tracking
        self.agent_directions = [None] * self.n_agents
        self.agent_at_station = [False] * self.n_agents
        self.agent_station_names = [None] * self.n_agents
        self.agent_dwell_times = [0] * self.n_agents
        self.trains_at_terminals = {'Stanmore': set(), 'Stratford': set()}
        
        # Collision prevention
        self.collision_prevention = CollisionPrevention(self)
        
        # Performance metrics
        self.current_metrics = self._initialize_metrics()
        self.headway_measurements = []
        self.last_train_times = {}
        self.journey_times = defaultdict(list)
        self.total_loops_completed = 0
        
        # Time configuration
        self.time_config = SimulationTimeConfig(self.seconds_per_step)
        
        # Initialize passenger model if enabled
        if self.enable_passengers:
            self._initialize_passenger_model()
    
    def _initialize_metrics(self) -> Dict:
        """Initialize performance metrics"""
        return {
            'total_passengers_served': 0,
            'total_waiting_time': 0,
            'average_headway': 0,
            'average_journey_time': 0,
            'trains_running': 0,
            'stuck_trains': 0,
            'loops_completed': 0
        }
    
    def _initialize_passenger_model(self):
        """Initialize the passenger model"""
        if self.passenger_model_type == 'numbat' and self.numbat_pickle:
            self.passenger_model = NUMBATPickleModel(
                self.numbat_pickle,
                passenger_scale=0.5,
                seconds_per_step=self.seconds_per_step,
                train_capacity=TRAIN_CAPACITY
            )
        else:
            raise ValueError(f"Unsupported passenger model type: {self.passenger_model_type}")
    
    def reset(self, **kwargs):
        """Reset the environment"""
        obs, info = super().reset(**kwargs)
        
        # Reset all tracking variables
        self.agent_directions = [None] * self.n_agents
        self.agent_at_station = [False] * self.n_agents
        self.agent_station_names = [None] * self.n_agents
        self.agent_dwell_times = [0] * self.n_agents
        self.trains_at_terminals = {'Stanmore': set(), 'Stratford': set()}
        
        # Reset metrics
        self.current_metrics = self._initialize_metrics()
        self.headway_measurements = []
        self.last_train_times = {}
        self.journey_times = defaultdict(list)
        self.total_loops_completed = 0
        
        # Distribute agents along the line
        self._distribute_agents()
        
        # Reset passenger model
        if self.enable_passengers and hasattr(self, 'passenger_model'):
            self.passenger_model.reset()
        
        return obs, info
    
    def _distribute_agents(self):
        """Distribute agents evenly along the line"""
        spacing = (TRACK_LENGTH - 20) // (self.n_agents // 2)
        
        for i in range(self.n_agents):
            if i < self.n_agents // 2:
                # Eastbound trains
                y_pos = self.eastbound_y
                x_pos = 10 + i * spacing
                direction = 1
            else:
                # Westbound trains
                y_pos = self.westbound_y
                x_pos = TRACK_LENGTH - 10 - (i - self.n_agents // 2) * spacing
                direction = -1
            
            self.agents[i].initial_position = (y_pos, x_pos)
            self.agents[i].position = (y_pos, x_pos)
            self.agents[i].direction = direction
            self.agent_directions[i] = direction
            self.agents[i].status = TrainState.MOVING
    
    def step(self, actions: Dict[int, int]):
        """Execute one simulation step"""
        # Generate passengers if model is enabled
        if self.enable_passengers:
            self.passenger_model.generate_passengers(self._elapsed_steps)
        
        # Process each agent's action
        for agent_id in range(self.n_agents):
            if agent_id in actions:
                self._process_agent_action(agent_id, actions[agent_id])
        
        # Call parent step
        obs, rewards, dones, info = super().step(actions)
        
        # Update metrics
        self._update_metrics()
        
        return obs, rewards, dones, info
    
    def _process_agent_action(self, agent_id: int, action: int):
        """Process individual agent action"""
        agent = self.agents[agent_id]
        if not agent.position:
            return
        
        old_position = agent.position
        
        # Check if action is safe
        safe_actions = self.collision_prevention.find_safe_actions(agent_id)
        if action not in safe_actions:
            action = JubileeLineActions.WAIT
        
        # Execute action
        new_position = self._execute_action(agent_id, action)
        
        # Update agent position
        if new_position != old_position:
            agent.position = new_position
            self.collision_prevention.update_stuck_status(agent_id, True)
            
            # Check if agent left station
            if self.agent_at_station[agent_id]:
                self.agent_at_station[agent_id] = False
                self.agent_station_names[agent_id] = None
        else:
            self.collision_prevention.update_stuck_status(agent_id, False)
    
    def _execute_action(self, agent_id: int, action: int) -> Tuple[int, int]:
        """Execute action and return new position"""
        agent = self.agents[agent_id]
        y, x = agent.position
        
        if action == JubileeLineActions.WAIT or action == JubileeLineActions.STOP_AT_STATION:
            return (y, x)
        elif action == JubileeLineActions.MOVE_LEFT:
            return (y, max(0, x - 1))
        elif action == JubileeLineActions.MOVE_RIGHT:
            return (y, min(TRACK_LENGTH - 1, x + 1))
        elif action == JubileeLineActions.SLOW_FORWARD:
            if self.agent_directions[agent_id] == 1:  # Eastbound
                return (y, min(TRACK_LENGTH - 1, x + 1))
            else:  # Westbound
                return (y, max(0, x - 1))
        elif action == JubileeLineActions.FAST_FORWARD:
            if self.agent_directions[agent_id] == 1:  # Eastbound
                return (y, min(TRACK_LENGTH - 1, x + 2))
            else:  # Westbound
                return (y, max(0, x - 2))
        
        return (y, x)
    
    def _get_current_station_name(self, agent_id: int) -> Optional[str]:
        """Get station name at agent position"""
        agent = self.agents[agent_id]
        if not agent.position:
            return None
        
        agent_x = agent.position[1]
        
        for i, station_x in enumerate(self.station_x_positions):
            if abs(agent_x - station_x) <= 1 and i < len(JUBILEE_STATIONS):
                return JUBILEE_STATIONS[i]['name']
        
        return None
    
    def _handle_terminal_turnaround(self, agent_id: int, agent) -> bool:
        """Handle train turnaround at terminal stations"""
        if not agent.position:
            return False
        
        x = agent.position[1]
        
        # Check if at Stanmore (westernmost)
        if x <= 11:
            if agent_id not in self.trains_at_terminals['Stanmore']:
                self.trains_at_terminals['Stanmore'].add(agent_id)
                self.agent_dwell_times[agent_id] = int(TURNAROUND_TIME / self.seconds_per_step)
                
                # Switch to eastbound
                agent.position = (self.eastbound_y, x)
                self.agent_directions[agent_id] = 1
                
                # Count completed loops
                self.total_loops_completed += 0.5
                
                return True
        
        # Check if at Stratford (easternmost)
        if x >= TRACK_LENGTH - 12:
            if agent_id not in self.trains_at_terminals['Stratford']:
                self.trains_at_terminals['Stratford'].add(agent_id)
                self.agent_dwell_times[agent_id] = int(TURNAROUND_TIME / self.seconds_per_step)
                
                # Switch to westbound
                agent.position = (self.westbound_y, x)
                self.agent_directions[agent_id] = -1
                
                # Count completed loops
                self.total_loops_completed += 0.5
                
                return True
        
        # Clear terminal tracking if train has left
        if agent_id in self.trains_at_terminals['Stanmore'] and x > 15:
            self.trains_at_terminals['Stanmore'].discard(agent_id)
        if agent_id in self.trains_at_terminals['Stratford'] and x < TRACK_LENGTH - 15:
            self.trains_at_terminals['Stratford'].discard(agent_id)
        
        return False
    
    def _get_desired_action(self, agent_id: int, agent) -> int:
        """Determine desired action for agent"""
        # Terminal handling
        if self._handle_terminal_turnaround(agent_id, agent):
            return JubileeLineActions.STOP_AT_STATION
        
        # Dwell countdown
        if self.agent_dwell_times[agent_id] > 0:
            self.agent_dwell_times[agent_id] -= 1
            return JubileeLineActions.WAIT
        
        # Check if stuck
        if agent_id in self.collision_prevention.get_stuck_trains():
            return JubileeLineActions.FAST_FORWARD
        
        # Station handling
        if agent.position and agent.position != agent.initial_position:
            station_name = self._get_current_station_name(agent_id)
            
            if station_name and not self.agent_at_station[agent_id]:
                self.agent_at_station[agent_id] = True
                self.agent_station_names[agent_id] = station_name
                
                # Handle passengers
                if self.enable_passengers:
                    direction = "eastbound" if agent.position[0] == self.eastbound_y else "westbound"
                    n_alight, n_board, dwell_time = self.passenger_model.process_train_at_station(
                        agent_id, station_name, self.env._elapsed_steps, direction
                    )
                    
                    # Track headways
                    station_key = f"{station_name}_{direction}"
                    current_time = self.env._elapsed_steps * self.seconds_per_step
                    if station_key in self.last_train_times:
                        headway = (current_time - self.last_train_times[station_key]) / 60
                        self.headway_measurements.append(headway)
                    self.last_train_times[station_key] = current_time
                    
                    # Cap dwell time
                    dwell_time = min(dwell_time, MAX_DWELL_TIME)
                    self.agent_dwell_times[agent_id] = int(dwell_time / self.seconds_per_step)
                    
                    return JubileeLineActions.STOP_AT_STATION
        
        # Default movement
        return JubileeLineActions.FAST_FORWARD if agent.position else JubileeLineActions.WAIT
    
    def _update_metrics(self):
        """Update performance metrics"""
        # Count active trains
        self.current_metrics['trains_running'] = sum(
            1 for agent in self.agents if agent.status == TrainState.MOVING
        )
        
        # Track stuck trains
        self.current_metrics['stuck_trains'] = len(self.collision_prevention.get_stuck_trains())
        
        # Update headway
        if self.headway_measurements:
            self.current_metrics['average_headway'] = np.mean(self.headway_measurements[-100:])
        
        # Update journey times
        if self.journey_times:
            all_times = [t for times in self.journey_times.values() for t in times]
            if all_times:
                self.current_metrics['average_journey_time'] = np.mean(all_times)
        
        # Update loop count
        self.current_metrics['loops_completed'] = self.total_loops_completed
        
        # Update passenger metrics
        if self.enable_passengers and hasattr(self, 'passenger_model'):
            passenger_stats = self.passenger_model.get_statistics()
            self.current_metrics['total_passengers_served'] = passenger_stats.get('total_served', 0)
            self.current_metrics['total_waiting_time'] = passenger_stats.get('total_waiting_time', 0)
    
    def run_simulation(self, steps: int = 2000) -> Dict:
        """Run simulation for specified number of steps"""
        actions = {}
        
        for step in range(steps):
            # Get desired actions for all agents
            for agent_id in range(self.n_agents):
                agent = self.agents[agent_id]
                if agent.status == TrainState.MOVING:
                    actions[agent_id] = self._get_desired_action(agent_id, agent)
                else:
                    actions[agent_id] = JubileeLineActions.WAIT
            
            # Execute step
            self.step(actions)
            
            # Print progress periodically
            if self.debug_mode and step % 100 == 0:
                self._print_progress(step)
        
        return self.current_metrics
    
    def _print_progress(self, step: int):
        """Print simulation progress"""
        current_time = self.time_config.get_time_string(step)
        print(f"\nStep {step} | Time: {current_time}")
        print(f"  Trains running: {self.current_metrics['trains_running']}")
        print(f"  Stuck trains: {self.current_metrics['stuck_trains']}")
        print(f"  Loops completed: {self.current_metrics['loops_completed']:.1f}")
        
        if self.enable_passengers:
            print(f"  Passengers served: {self.current_metrics['total_passengers_served']}")
            print(f"  Avg headway: {self.current_metrics['average_headway']:.1f} min")


def main():
    """Run Jubilee Line simulation"""
    import sys
    
    # Determine day to simulate
    day = sys.argv[1] if len(sys.argv) > 1 else 'friday'
    pickle_file = f'preprocessed/jubilee_{day}.pkl'
    
    # Check for preprocessed data
    if not os.path.exists(pickle_file):
        raise FileNotFoundError(
            f"Pickle file {pickle_file} not found. "
            "Please run: python preprocess_numbat.py"
        )
    
    # Create and run environment
    env = FixedJubileeLine(
        n_agents=30,
        enable_passengers=True,
        passenger_model_type='numbat',
        numbat_pickle=pickle_file,
        seconds_per_step=5,
        debug_mode=True
    )
    
    obs, info = env.reset()
    print(f"\nSimulating Jubilee Line ({day})")
    print(f"  • {env.n_agents} trains")
    print(f"  • Real TfL NUMBAT passenger data")
    print(f"  • Maximum dwell time: {MAX_DWELL_TIME} seconds")
    
    metrics = env.run_simulation(steps=2000)
    
    print("\n" + "="*50)
    print("SIMULATION COMPLETE")
    print("="*50)
    print(f"Loops completed: {metrics['loops_completed']:.1f}")
    print(f"Passengers served: {metrics['total_passengers_served']:,}")
    print(f"Average headway: {metrics['average_headway']:.1f} minutes")
    print(f"Average journey time: {metrics['average_journey_time']:.1f} minutes")
    
    return env


if __name__ == "__main__":
    main()