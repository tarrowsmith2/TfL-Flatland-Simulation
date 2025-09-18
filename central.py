"""
Central Line Environment - Multi-agent train simulation with North Acton junction
Based on London Underground Central Line with real TfL NUMBAT passenger data
"""

import numpy as np
import pandas as pd
import os
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from collections import defaultdict, deque

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", module="flatland")

# Import shared components
from passenger_classes import Passenger, Platform, CentralTrainLoad
from simulation_time_config import SimulationTimeConfig
from central_numbat_pickle_model import CentralNUMBATPickleModel

# Import Flatland components
from flatland.envs.rail_env import RailEnv, RailEnvActions
from flatland.core.grid.rail_env_grid import RailEnvTransitions
from flatland.envs.rail_grid_transition_map import RailGridTransitionMap
from flatland.envs.observations import GlobalObsForRailEnv
from flatland.envs.malfunction_generators import MalfunctionParameters, ParamMalfunctionGen
from flatland.envs.line_generators import Line
from flatland.envs.step_utils.states import TrainState


# ====================== JOURNEY TIMES ======================

CENTRAL_LINE_JOURNEY_TIMES = {
    'main_line': [
        ('West Ruislip', 'Ruislip Gardens', 2),
        ('Ruislip Gardens', 'South Ruislip', 2),
        ('South Ruislip', 'Northolt', 3),
        ('Northolt', 'Greenford', 2),
        ('Greenford', 'Perivale', 2),
        ('Perivale', 'Hanger Lane', 2),
        ('Hanger Lane', 'North Acton', 2),
        ('North Acton', 'East Acton', 2),
        ('East Acton', 'White City', 2),
        ('White City', 'Shepherd\'s Bush', 2),
        ('Shepherd\'s Bush', 'Holland Park', 2),
        ('Holland Park', 'Notting Hill Gate', 2),
        ('Notting Hill Gate', 'Queensway', 2),
        ('Queensway', 'Lancaster Gate', 2),
        ('Lancaster Gate', 'Marble Arch', 2),
        ('Marble Arch', 'Bond Street', 1),
        ('Bond Street', 'Oxford Circus', 1),
        ('Oxford Circus', 'Tottenham Court Road', 1),
        ('Tottenham Court Road', 'Holborn', 2),
        ('Holborn', 'Chancery Lane', 1),
        ('Chancery Lane', 'St. Paul\'s', 2),
        ('St. Paul\'s', 'Bank', 2),
        ('Bank', 'Liverpool Street', 2),
        ('Liverpool Street', 'Bethnal Green', 3),
        ('Bethnal Green', 'Mile End', 2),
        ('Mile End', 'Stratford', 3),
        ('Stratford', 'Leyton', 2),
        ('Leyton', 'Leytonstone', 2),
        ('Leytonstone', 'Wanstead', 2),
        ('Wanstead', 'Redbridge', 2),
        ('Redbridge', 'Gants Hill', 1),
        ('Gants Hill', 'Newbury Park', 2),
        ('Newbury Park', 'Barkingside', 2),
        ('Barkingside', 'Fairlop', 1),
        ('Fairlop', 'Hainault', 2),
        ('Hainault', 'Grange Hill', 1),
        ('Grange Hill', 'Chigwell', 2),
        ('Chigwell', 'Roding Valley', 2),
        ('Roding Valley', 'Woodford', 2)
    ],
    'ealing_branch': [
        ('North Acton', 'West Acton', 2),
        ('West Acton', 'Ealing Broadway', 3)
    ]
}


# ====================== STATION DATA ======================

CENTRAL_STATIONS_MAIN = [
    "West Ruislip", "Ruislip Gardens", "South Ruislip", "Northolt",
    "Greenford", "Perivale", "Hanger Lane", "North Acton",
    "East Acton", "White City", "Shepherd's Bush", "Holland Park",
    "Notting Hill Gate", "Queensway", "Lancaster Gate", "Marble Arch",
    "Bond Street", "Oxford Circus", "Tottenham Court Road", "Holborn",
    "Chancery Lane", "St. Paul's", "Bank", "Liverpool Street",
    "Bethnal Green", "Mile End", "Stratford", "Leyton",
    "Leytonstone", "Wanstead", "Redbridge", "Gants Hill",
    "Newbury Park", "Barkingside", "Fairlop", "Hainault",
    "Grange Hill", "Chigwell", "Roding Valley", "Woodford"
]

CENTRAL_STATIONS_EALING = [
    "North Acton", "West Acton", "Ealing Broadway"
]

MAJOR_CENTRAL_STATIONS = [
    'North Acton', 'White City', 'Notting Hill Gate', 'Bond Street',
    'Oxford Circus', 'Tottenham Court Road', 'Holborn', 'Bank',
    'Liverpool Street', 'Stratford', 'Ealing Broadway'
]


# ====================== CONSTANTS ======================

# Layout parameters
MAIN_LINE_LENGTH = 250
BRANCH_LINE_LENGTH = 30
STATION_SPACING = 6
PLATFORM_LENGTH = 2
NORTH_ACTON_X = 45  # Junction position

# Timing parameters
DEFAULT_SECONDS_PER_STEP = 5
TURNAROUND_TIME = 180  # seconds
MAX_DWELL_TIME = 45  # seconds
BASE_DWELL_TIME = 20  # seconds
MAJOR_STATION_DWELL = 30  # seconds

# Train parameters
DEFAULT_N_AGENTS = 35
TRAIN_CAPACITY = 900
MIN_TRAIN_SEPARATION = 3


# ====================== ACTION DEFINITIONS ======================

class CentralLineActions:
    """Action definitions for Central Line trains"""
    WAIT = 0
    MOVE_LEFT = 1
    MOVE_RIGHT = 2
    SLOW_FORWARD = 3
    FAST_FORWARD = 4
    STOP_AT_STATION = 5
    SWITCH_TO_BRANCH = 6
    SWITCH_TO_MAIN = 7


# ====================== ROUTE MANAGEMENT ======================

@dataclass
class TrainRoute:
    """Defines a train's route through the network"""
    route_type: str  # 'main_only' or 'via_ealing'
    stations: List[str]
    current_index: int = 0
    direction: int = 1  # 1 for east/outbound, -1 for west/inbound


class RouteManager:
    """Manages train routing including Ealing branch"""
    
    def __init__(self, n_agents: int):
        self.n_agents = n_agents
        self.train_routes = {}
        self._assign_routes()
    
    def _assign_routes(self):
        """Assign routes to trains (some via Ealing, most on main line)"""
        ealing_trains = set(range(0, self.n_agents, 5))  # Every 5th train
        
        for agent_id in range(self.n_agents):
            if agent_id in ealing_trains:
                self.train_routes[agent_id] = TrainRoute(
                    route_type='via_ealing',
                    stations=self._get_ealing_route()
                )
            else:
                self.train_routes[agent_id] = TrainRoute(
                    route_type='main_only',
                    stations=CENTRAL_STATIONS_MAIN.copy()
                )
    
    def _get_ealing_route(self) -> List[str]:
        """Get station list for trains going via Ealing"""
        route = []
        # West Ruislip to North Acton
        route.extend(CENTRAL_STATIONS_MAIN[:8])
        # Branch to Ealing
        route.extend(['West Acton', 'Ealing Broadway'])
        # Return via North Acton
        route.append('North Acton')
        # Continue to Woodford
        route.extend(CENTRAL_STATIONS_MAIN[8:])
        return route
    
    def should_take_branch(self, agent_id: int, current_station: str) -> bool:
        """Check if train should take Ealing branch at North Acton"""
        if agent_id not in self.train_routes:
            return False
        
        route = self.train_routes[agent_id]
        if route.route_type != 'via_ealing':
            return False
        
        return (current_station == 'North Acton' and 
                route.direction == 1 and 
                'West Acton' in route.stations[route.current_index:route.current_index + 3])
    
    def get_next_station(self, agent_id: int) -> Optional[str]:
        """Get next station for train"""
        if agent_id not in self.train_routes:
            return None
        
        route = self.train_routes[agent_id]
        next_idx = route.current_index + route.direction
        
        if 0 <= next_idx < len(route.stations):
            return route.stations[next_idx]
        return None


# ====================== COLLISION PREVENTION ======================

class CentralCollisionPrevention:
    """Enhanced collision prevention for Central Line with junction"""
    
    def __init__(self, env, min_separation: int = MIN_TRAIN_SEPARATION):
        self.env = env
        self.min_separation = min_separation
        self.stuck_trains = set()
        self.stuck_counters = defaultdict(int)
        self.junction_queue = deque()
        self.junction_occupied = False
        self.junction_lock_agent = None
    
    def is_path_clear(self, agent_id: int, new_position: Tuple[int, int]) -> bool:
        """Check if path is clear including junction safety"""
        # Check junction area
        if self._is_junction_area(new_position):
            if not self._can_enter_junction(agent_id):
                return False
        
        # Standard collision check
        for other_id, other_agent in enumerate(self.env.agents):
            if other_id == agent_id or not other_agent.position:
                continue
            
            if other_agent.position == new_position:
                return False
            
            # Same track separation
            if other_agent.position[0] == new_position[0]:
                distance = abs(other_agent.position[1] - new_position[1])
                if distance < self.min_separation:
                    return False
        
        return True
    
    def _is_junction_area(self, position: Tuple[int, int]) -> bool:
        """Check if position is in junction area"""
        x = position[1]
        return NORTH_ACTON_X - 3 <= x <= NORTH_ACTON_X + 3
    
    def _can_enter_junction(self, agent_id: int) -> bool:
        """Check if agent can enter junction"""
        if self.junction_lock_agent == agent_id:
            return True
        
        if self.junction_occupied:
            if agent_id not in self.junction_queue:
                self.junction_queue.append(agent_id)
            return False
        
        # Grant access if first in queue or no queue
        if not self.junction_queue or self.junction_queue[0] == agent_id:
            self.junction_lock_agent = agent_id
            self.junction_occupied = True
            if self.junction_queue and self.junction_queue[0] == agent_id:
                self.junction_queue.popleft()
            return True
        
        return False
    
    def release_junction(self, agent_id: int):
        """Release junction lock"""
        if self.junction_lock_agent == agent_id:
            self.junction_lock_agent = None
            self.junction_occupied = False
    
    def find_safe_actions(self, agent_id: int) -> List[int]:
        """Find all safe actions for an agent"""
        agent = self.env.agents[agent_id]
        if not agent.position:
            return [CentralLineActions.WAIT]
        
        safe_actions = []
        y, x = agent.position
        
        # Test positions for each action
        test_actions = [
            (CentralLineActions.WAIT, (y, x)),
            (CentralLineActions.MOVE_LEFT, (y, x - 1)),
            (CentralLineActions.MOVE_RIGHT, (y, x + 1)),
            (CentralLineActions.SLOW_FORWARD, (y, x + 1)),
            (CentralLineActions.FAST_FORWARD, (y, x + 2)),
            (CentralLineActions.STOP_AT_STATION, (y, x))
        ]
        
        for action, test_pos in test_actions:
            if action in [CentralLineActions.WAIT, CentralLineActions.STOP_AT_STATION]:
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
            if self.stuck_counters[agent_id] > 15:
                self.stuck_trains.add(agent_id)


# ====================== MAIN ENVIRONMENT ======================

class CentralLineEnvironment(RailEnv):
    """
    Central Line environment with North Acton junction and passenger modeling.
    
    Features:
    - Main line from West Ruislip to Woodford via Hainault loop
    - Ealing Broadway branch via North Acton
    - Real TfL NUMBAT passenger data integration
    - Junction management and route planning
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
        Initialize Central Line environment.
        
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
        
        # Generate complex track layout with junction
        rail_generator = self._create_complex_layout()
        
        # Initialize parent RailEnv
        super().__init__(
            width=MAIN_LINE_LENGTH,
            height=8,  # More tracks for junction
            number_of_agents=n_agents,
            rail_generator=rail_generator,
            obs_builder_object=GlobalObsForRailEnv(),
            malfunction_generator=None,
            remove_agents_at_target=False
        )
        
        # Initialize components
        self._initialize_components()
    
    def _create_complex_layout(self):
        """Create track layout with North Acton junction"""
        # This would create a more complex layout with branching
        # For simplicity, using a basic layout here
        transitions = RailEnvTransitions()
        cells = []
        
        for _ in range(MAIN_LINE_LENGTH):
            cells.append(transitions.rotate_transition(
                transitions.get_transition((1, 0, 0, 1), (0, 1, 1, 0)),
                90
            ))
        
        return Line(
            cells,
            num_agents_per_line=self.n_agents,
            num_lines=1,
            grid_mode=True
        )
    
    def _initialize_components(self):
        """Initialize environment components"""
        # Track configuration
        self.eastbound_y = 2
        self.westbound_y = 3
        self.ealing_branch_y = 5
        
        # Station positions on main line
        self.main_station_positions = self._calculate_station_positions(
            CENTRAL_STATIONS_MAIN, MAIN_LINE_LENGTH
        )
        
        # Station positions on Ealing branch
        self.branch_station_positions = {
            'West Acton': NORTH_ACTON_X + 10,
            'Ealing Broadway': NORTH_ACTON_X + 20
        }
        
        # Routing
        self.route_manager = RouteManager(self.n_agents)
        
        # Agent state tracking
        self.agent_directions = [None] * self.n_agents
        self.agent_at_station = [False] * self.n_agents
        self.agent_station_names = [None] * self.n_agents
        self.agent_dwell_times = [0] * self.n_agents
        self.agent_on_branch = [False] * self.n_agents
        self.trains_at_terminals = {
            'West Ruislip': set(),
            'Woodford': set(),
            'Ealing Broadway': set()
        }
        
        # Collision prevention with junction management
        self.collision_prevention = CentralCollisionPrevention(self)
        
        # Performance metrics
        self.current_metrics = self._initialize_metrics()
        self.headway_measurements = defaultdict(list)
        self.last_train_times = {}
        self.journey_times = defaultdict(list)
        self.total_loops_completed = 0
        
        # Time configuration
        self.time_config = SimulationTimeConfig(self.seconds_per_step)
        
        # Initialize passenger model
        if self.enable_passengers:
            self._initialize_passenger_model()
    
    def _calculate_station_positions(self, stations: List[str], track_length: int) -> Dict[str, int]:
        """Calculate x-positions for stations"""
        positions = {}
        spacing = (track_length - 20) / (len(stations) - 1)
        
        for i, station in enumerate(stations):
            positions[station] = int(10 + i * spacing)
        
        return positions
    
    def _initialize_metrics(self) -> Dict:
        """Initialize performance metrics"""
        return {
            'total_passengers_served': 0,
            'total_waiting_time': 0,
            'average_headway_main': 0,
            'average_headway_branch': 0,
            'average_journey_time': 0,
            'trains_running': 0,
            'stuck_trains': 0,
            'loops_completed': 0,
            'junction_delays': 0,
            'branch_services': 0
        }
    
    def _initialize_passenger_model(self):
        """Initialize the passenger model"""
        if self.passenger_model_type == 'numbat' and self.numbat_pickle:
            self.passenger_model = CentralNUMBATPickleModel(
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
        self.agent_on_branch = [False] * self.n_agents
        self.trains_at_terminals = {
            'West Ruislip': set(),
            'Woodford': set(),
            'Ealing Broadway': set()
        }
        
        # Reset routing
        self.route_manager = RouteManager(self.n_agents)
        
        # Reset collision prevention
        self.collision_prevention = CentralCollisionPrevention(self)
        
        # Reset metrics
        self.current_metrics = self._initialize_metrics()
        self.headway_measurements = defaultdict(list)
        self.last_train_times = {}
        self.journey_times = defaultdict(list)
        self.total_loops_completed = 0
        
        # Distribute agents
        self._distribute_agents()
        
        # Reset passenger model
        if self.enable_passengers and hasattr(self, 'passenger_model'):
            self.passenger_model.reset()
        
        return obs, info
    
    def _distribute_agents(self):
        """Distribute agents along the line with some on Ealing branch"""
        main_line_trains = [i for i in range(self.n_agents) 
                           if self.route_manager.train_routes[i].route_type == 'main_only']
        ealing_trains = [i for i in range(self.n_agents) 
                        if self.route_manager.train_routes[i].route_type == 'via_ealing']
        
        # Distribute main line trains
        if main_line_trains:
            spacing = (MAIN_LINE_LENGTH - 40) // (len(main_line_trains) // 2 + 1)
            
            for idx, agent_id in enumerate(main_line_trains):
                if idx < len(main_line_trains) // 2:
                    # Eastbound
                    y_pos = self.eastbound_y
                    x_pos = 20 + idx * spacing
                    direction = 1
                else:
                    # Westbound
                    rel_idx = idx - len(main_line_trains) // 2
                    y_pos = self.westbound_y
                    x_pos = MAIN_LINE_LENGTH - 20 - rel_idx * spacing
                    direction = -1
                
                self.agents[agent_id].initial_position = (y_pos, x_pos)
                self.agents[agent_id].position = (y_pos, x_pos)
                self.agents[agent_id].direction = direction
                self.agent_directions[agent_id] = direction
                self.agents[agent_id].status = TrainState.MOVING
        
        # Place some Ealing trains on branch initially
        for idx, agent_id in enumerate(ealing_trains[:2]):
            if idx == 0:
                # At Ealing Broadway
                y_pos = self.ealing_branch_y
                x_pos = self.branch_station_positions['Ealing Broadway']
            else:
                # At West Acton
                y_pos = self.ealing_branch_y
                x_pos = self.branch_station_positions['West Acton']
            
            self.agents[agent_id].initial_position = (y_pos, x_pos)
            self.agents[agent_id].position = (y_pos, x_pos)
            self.agents[agent_id].direction = -1  # Heading back to main
            self.agent_directions[agent_id] = -1
            self.agent_on_branch[agent_id] = True
            self.agents[agent_id].status = TrainState.MOVING
    
    def step(self, actions: Dict[int, int]):
        """Execute one simulation step"""
        # Generate passengers
        if self.enable_passengers:
            self.passenger_model.generate_passengers(self._elapsed_steps)
        
        # Process actions
        for agent_id in range(self.n_agents):
            if agent_id in actions:
                self._process_agent_action(agent_id, actions[agent_id])
        
        # Parent step
        obs, rewards, dones, info = super().step(actions)
        
        # Update metrics
        self._update_metrics()
        
        return obs, rewards, dones, info
    
    def _process_agent_action(self, agent_id: int, action: int):
        """Process individual agent action including branch switching"""
        agent = self.agents[agent_id]
        if not agent.position:
            return
        
        old_position = agent.position
        
        # Check junction switching
        if action == CentralLineActions.SWITCH_TO_BRANCH:
            if self._can_switch_to_branch(agent_id):
                self._switch_to_branch(agent_id)
                return
        elif action == CentralLineActions.SWITCH_TO_MAIN:
            if self._can_switch_to_main(agent_id):
                self._switch_to_main(agent_id)
                return
        
        # Check action safety
        safe_actions = self.collision_prevention.find_safe_actions(agent_id)
        if action not in safe_actions:
            action = CentralLineActions.WAIT
        
        # Execute action
        new_position = self._execute_action(agent_id, action)
        
        # Update position
        if new_position != old_position:
            agent.position = new_position
            self.collision_prevention.update_stuck_status(agent_id, True)
            
            # Check if leaving junction
            if not self.collision_prevention._is_junction_area(new_position):
                self.collision_prevention.release_junction(agent_id)
            
            # Update station status
            if self.agent_at_station[agent_id]:
                self.agent_at_station[agent_id] = False
                self.agent_station_names[agent_id] = None
        else:
            self.collision_prevention.update_stuck_status(agent_id, False)
    
    def _can_switch_to_branch(self, agent_id: int) -> bool:
        """Check if train can switch to Ealing branch"""
        agent = self.agents[agent_id]
        if not agent.position or self.agent_on_branch[agent_id]:
            return False
        
        # Must be at North Acton junction
        station = self._get_current_station_name(agent_id)
        if station != 'North Acton':
            return False
        
        # Check route manager
        return self.route_manager.should_take_branch(agent_id, station)
    
    def _can_switch_to_main(self, agent_id: int) -> bool:
        """Check if train can return to main line"""
        if not self.agent_on_branch[agent_id]:
            return False
        
        agent = self.agents[agent_id]
        if not agent.position:
            return False
        
        # Must be back at North Acton junction area
        x = agent.position[1]
        return abs(x - NORTH_ACTON_X) <= 2
    
    def _switch_to_branch(self, agent_id: int):
        """Switch train to Ealing branch"""
        agent = self.agents[agent_id]
        agent.position = (self.ealing_branch_y, NORTH_ACTON_X)
        self.agent_on_branch[agent_id] = True
        self.current_metrics['branch_services'] += 1
    
    def _switch_to_main(self, agent_id: int):
        """Switch train back to main line"""
        agent = self.agents[agent_id]
        # Determine which main track based on direction
        y = self.westbound_y if self.agent_directions[agent_id] == -1 else self.eastbound_y
        agent.position = (y, NORTH_ACTON_X)
        self.agent_on_branch[agent_id] = False
    
    def _execute_action(self, agent_id: int, action: int) -> Tuple[int, int]:
        """Execute action and return new position"""
        agent = self.agents[agent_id]
        y, x = agent.position
        
        if action == CentralLineActions.WAIT or action == CentralLineActions.STOP_AT_STATION:
            return (y, x)
        elif action == CentralLineActions.MOVE_LEFT:
            return (y, max(0, x - 1))
        elif action == CentralLineActions.MOVE_RIGHT:
            return (y, min(MAIN_LINE_LENGTH - 1, x + 1))
        elif action == CentralLineActions.SLOW_FORWARD:
            if self.agent_directions[agent_id] == 1:
                return (y, min(MAIN_LINE_LENGTH - 1, x + 1))
            else:
                return (y, max(0, x - 1))
        elif action == CentralLineActions.FAST_FORWARD:
            if self.agent_directions[agent_id] == 1:
                return (y, min(MAIN_LINE_LENGTH - 1, x + 2))
            else:
                return (y, max(0, x - 2))
        
        return (y, x)
    
    def _get_current_station_name(self, agent_id: int) -> Optional[str]:
        """Get station name at agent position"""
        agent = self.agents[agent_id]
        if not agent.position:
            return None
        
        x = agent.position[1]
        
        # Check branch stations
        if self.agent_on_branch[agent_id]:
            for station, pos in self.branch_station_positions.items():
                if abs(x - pos) <= 1:
                    return station
        
        # Check main line stations
        for station, pos in self.main_station_positions.items():
            if abs(x - pos) <= 1:
                return station
        
        return None
    
    def _handle_terminal_turnaround(self, agent_id: int) -> bool:
        """Handle train turnaround at terminals"""
        agent = self.agents[agent_id]
        if not agent.position:
            return False
        
        x = agent.position[1]
        station = self._get_current_station_name(agent_id)
        
        # Terminal stations
        terminals = {
            'West Ruislip': (x <= 12, self.eastbound_y, 1),
            'Woodford': (x >= MAIN_LINE_LENGTH - 12, self.westbound_y, -1),
            'Ealing Broadway': (self.agent_on_branch[agent_id] and x >= NORTH_ACTON_X + 18,
                               self.ealing_branch_y, -1)
        }
        
        for terminal, (condition, new_y, new_dir) in terminals.items():
            if condition and station == terminal:
                if agent_id not in self.trains_at_terminals[terminal]:
                    self.trains_at_terminals[terminal].add(agent_id)
                    self.agent_dwell_times[agent_id] = int(TURNAROUND_TIME / self.seconds_per_step)
                    
                    # Update position and direction
                    agent.position = (new_y, x)
                    self.agent_directions[agent_id] = new_dir
                    
                    # Count loops
                    if terminal in ['West Ruislip', 'Woodford']:
                        self.total_loops_completed += 0.5
                    
                    return True
        
        # Clear terminal tracking when leaving
        for terminal in self.trains_at_terminals:
            if agent_id in self.trains_at_terminals[terminal]:
                if terminal == 'West Ruislip' and x > 15:
                    self.trains_at_terminals[terminal].discard(agent_id)
                elif terminal == 'Woodford' and x < MAIN_LINE_LENGTH - 15:
                    self.trains_at_terminals[terminal].discard(agent_id)
                elif terminal == 'Ealing Broadway' and not self.agent_on_branch[agent_id]:
                    self.trains_at_terminals[terminal].discard(agent_id)
        
        return False
    
    def _get_desired_action(self, agent_id: int) -> int:
        """Determine desired action for agent including branch decisions"""
        agent = self.agents[agent_id]
        
        # Terminal handling
        if self._handle_terminal_turnaround(agent_id):
            return CentralLineActions.STOP_AT_STATION
        
        # Dwell countdown
        if self.agent_dwell_times[agent_id] > 0:
            self.agent_dwell_times[agent_id] -= 1
            return CentralLineActions.WAIT
        
        # Junction decisions
        station = self._get_current_station_name(agent_id)
        if station == 'North Acton':
            if self._can_switch_to_branch(agent_id):
                return CentralLineActions.SWITCH_TO_BRANCH
            elif self._can_switch_to_main(agent_id):
                return CentralLineActions.SWITCH_TO_MAIN
        
        # Check if stuck
        if agent_id in self.collision_prevention.stuck_trains:
            return CentralLineActions.FAST_FORWARD
        
        # Station handling
        if agent.position and station and not self.agent_at_station[agent_id]:
            self.agent_at_station[agent_id] = True
            self.agent_station_names[agent_id] = station
            
            # Handle passengers
            if self.enable_passengers:
                direction = "eastbound" if self.agent_directions[agent_id] == 1 else "westbound"
                n_alight, n_board, dwell_time = self.passenger_model.process_train_at_station(
                    agent_id, station, self._elapsed_steps, direction
                )
                
                # Track headways
                line_type = "branch" if self.agent_on_branch[agent_id] else "main"
                station_key = f"{station}_{direction}_{line_type}"
                current_time = self._elapsed_steps * self.seconds_per_step
                
                if station_key in self.last_train_times:
                    headway = (current_time - self.last_train_times[station_key]) / 60
                    self.headway_measurements[line_type].append(headway)
                self.last_train_times[station_key] = current_time
                
                # Set dwell time (longer at major stations)
                if station in MAJOR_CENTRAL_STATIONS:
                    base_dwell = MAJOR_STATION_DWELL
                else:
                    base_dwell = BASE_DWELL_TIME
                
                dwell_time = min(max(dwell_time, base_dwell), MAX_DWELL_TIME)
                self.agent_dwell_times[agent_id] = int(dwell_time / self.seconds_per_step)
                
                return CentralLineActions.STOP_AT_STATION
        
        # Default movement
        return CentralLineActions.FAST_FORWARD if agent.position else CentralLineActions.WAIT
    
    def _update_metrics(self):
        """Update performance metrics"""
        # Count active trains
        self.current_metrics['trains_running'] = sum(
            1 for agent in self.agents if agent.status == TrainState.MOVING
        )
        
        # Track stuck trains
        self.current_metrics['stuck_trains'] = len(self.collision_prevention.stuck_trains)
        
        # Update headways
        if self.headway_measurements.get('main'):
            self.current_metrics['average_headway_main'] = np.mean(
                self.headway_measurements['main'][-50:]
            )
        
        if self.headway_measurements.get('branch'):
            self.current_metrics['average_headway_branch'] = np.mean(
                self.headway_measurements['branch'][-20:]
            )
        
        # Update journey times
        if self.journey_times:
            all_times = [t for times in self.journey_times.values() for t in times[-50:]]
            if all_times:
                self.current_metrics['average_journey_time'] = np.mean(all_times)
        
        # Update loop count
        self.current_metrics['loops_completed'] = self.total_loops_completed
        
        # Update junction delays
        self.current_metrics['junction_delays'] = len(self.collision_prevention.junction_queue)
        
        # Update passenger metrics
        if self.enable_passengers and hasattr(self, 'passenger_model'):
            passenger_stats = self.passenger_model.get_statistics()
            self.current_metrics['total_passengers_served'] = passenger_stats.get('total_served', 0)
            self.current_metrics['total_waiting_time'] = passenger_stats.get('total_waiting_time', 0)
    
    def run_simulation(self, steps: int = 2500) -> Dict:
        """Run simulation for specified number of steps"""
        actions = {}
        
        for step in range(steps):
            # Get desired actions for all agents
            for agent_id in range(self.n_agents):
                agent = self.agents[agent_id]
                if agent.status == TrainState.MOVING:
                    actions[agent_id] = self._get_desired_action(agent_id)
                else:
                    actions[agent_id] = CentralLineActions.WAIT
            
            # Execute step
            self.step(actions)
            
            # Print progress
            if self.debug_mode and step % 100 == 0:
                self._print_progress(step)
        
        return self.current_metrics
    
    def _print_progress(self, step: int):
        """Print simulation progress"""
        current_time = self.time_config.get_time_string(step)
        print(f"\nStep {step} | Time: {current_time}")
        print(f"  Trains running: {self.current_metrics['trains_running']}")
        print(f"  Stuck trains: {self.current_metrics['stuck_trains']}")
        print(f"  Junction queue: {self.current_metrics['junction_delays']}")
        print(f"  Loops completed: {self.current_metrics['loops_completed']:.1f}")
        print(f"  Branch services: {self.current_metrics['branch_services']}")
        
        if self.enable_passengers:
            print(f"  Passengers served: {self.current_metrics['total_passengers_served']}")
            print(f"  Avg headway (main): {self.current_metrics['average_headway_main']:.1f} min")
            print(f"  Avg headway (branch): {self.current_metrics['average_headway_branch']:.1f} min")
    
    def get_performance_summary(self) -> str:
        """Get formatted performance summary"""
        summary = [
            "\n" + "="*60,
            "CENTRAL LINE SIMULATION SUMMARY",
            "="*60,
            f"Simulation Time: {self.time_config.get_time_string(self._elapsed_steps)}",
            f"Total Steps: {self._elapsed_steps}",
            "",
            "TRAIN OPERATIONS",
            f"  Trains Running: {self.current_metrics['trains_running']}/{self.n_agents}",
            f"  Loops Completed: {self.current_metrics['loops_completed']:.1f}",
            f"  Branch Services: {self.current_metrics['branch_services']}",
            f"  Stuck Trains: {self.current_metrics['stuck_trains']}",
            f"  Junction Queue: {self.current_metrics['junction_delays']}",
            "",
            "SERVICE QUALITY",
            f"  Average Headway (Main): {self.current_metrics['average_headway_main']:.1f} minutes",
            f"  Average Headway (Branch): {self.current_metrics['average_headway_branch']:.1f} minutes",
            f"  Average Journey Time: {self.current_metrics['average_journey_time']:.1f} minutes",
        ]
        
        if self.enable_passengers:
            summary.extend([
                "",
                "PASSENGER SERVICE",
                f"  Total Passengers Served: {self.current_metrics['total_passengers_served']:,}",
                f"  Average Wait Time: {self.current_metrics['total_waiting_time']/max(1, self.current_metrics['total_passengers_served']):.1f} seconds"
            ])
        
        summary.append("="*60)
        return "\n".join(summary)


def main():
    """Run Central Line simulation"""
    import sys
    
    # Determine day to simulate
    day = sys.argv[1] if len(sys.argv) > 1 else 'friday'
    pickle_file = f'preprocessed/central_{day}.pkl'
    
    # Check for preprocessed data
    if not os.path.exists(pickle_file):
        raise FileNotFoundError(
            f"Pickle file {pickle_file} not found. "
            "Please run: python preprocess_central_numbat.py"
        )
    
    # Create and run environment
    env = CentralLineEnvironment(
        n_agents=35,
        enable_passengers=True,
        passenger_model_type='numbat',
        numbat_pickle=pickle_file,
        seconds_per_step=5,
        debug_mode=True
    )
    
    obs, info = env.reset()
    print(f"\nSimulating Central Line ({day})")
    print(f"  • {env.n_agents} trains")
    print(f"  • North Acton junction with Ealing Broadway branch")
    print(f"  • Real TfL NUMBAT passenger data")
    print(f"  • Maximum dwell time: {MAX_DWELL_TIME} seconds")
    
    # Run simulation
    metrics = env.run_simulation(steps=2500)
    
    # Print summary
    print(env.get_performance_summary())
    
    return env


if __name__ == "__main__":
    main()