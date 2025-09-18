"""
Central Line NUMBAT Pickle Model - Passenger simulation using preprocessed TfL data
Handles North Acton junction and Ealing Broadway branch with real passenger flows
"""

import pickle
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import os

# Import shared classes and time config
from passenger_classes import Passenger, Platform, CentralTrainLoad
from simulation_time_config import SimulationTimeConfig


# ====================== STATION DEFINITIONS ======================

CENTRAL_STATIONS = [
    # Main line (West to East)
    {"name": "West Ruislip", "id": "940GZZLUWR", "zone": 6},
    {"name": "Ruislip Gardens", "id": "940GZZLURG", "zone": 5},
    {"name": "South Ruislip", "id": "940GZZLUSR", "zone": 5},
    {"name": "Northolt", "id": "940GZZLUNHT", "zone": 5},
    {"name": "Greenford", "id": "940GZZLUGFD", "zone": 4},
    {"name": "Perivale", "id": "940GZZLUPVL", "zone": 4},
    {"name": "Hanger Lane", "id": "940GZZLUHNL", "zone": 3},
    {"name": "North Acton", "id": "940GZZLUNAC", "zone": 3},
    {"name": "East Acton", "id": "940GZZLUEAC", "zone": 2},
    {"name": "White City", "id": "940GZZLUWCY", "zone": 2},
    {"name": "Shepherds Bush", "id": "940GZZLUSBC", "zone": 2},
    {"name": "Holland Park", "id": "940GZZLUHPK", "zone": 2},
    {"name": "Notting Hill Gate", "id": "940GZZLUNHG", "zone": 1},
    {"name": "Queensway", "id": "940GZZLUQWY", "zone": 1},
    {"name": "Lancaster Gate", "id": "940GZZLULGT", "zone": 1},
    {"name": "Marble Arch", "id": "940GZZLUMBA", "zone": 1},
    {"name": "Bond Street", "id": "940GZZLUBND", "zone": 1},
    {"name": "Oxford Circus", "id": "940GZZLUOXC", "zone": 1},
    {"name": "Tottenham Court Road", "id": "940GZZLUTCR", "zone": 1},
    {"name": "Holborn", "id": "940GZZLUHBN", "zone": 1},
    {"name": "Chancery Lane", "id": "940GZZLUCHL", "zone": 1},
    {"name": "St. Pauls", "id": "940GZZLUSPU", "zone": 1},
    {"name": "Bank", "id": "940GZZLUBNK", "zone": 1},
    {"name": "Liverpool Street", "id": "940GZZLULVT", "zone": 1},
    {"name": "Bethnal Green", "id": "940GZZLUBNG", "zone": 2},
    {"name": "Mile End", "id": "940GZZLUMED", "zone": 2},
    {"name": "Stratford", "id": "940GZZLUSTD", "zone": 3},
    {"name": "Leyton", "id": "940GZZLULYN", "zone": 3},
    {"name": "Leytonstone", "id": "940GZZLULYS", "zone": 3},
    {"name": "Snaresbrook", "id": "940GZZLUSNB", "zone": 4},
    {"name": "South Woodford", "id": "940GZZLUSWF", "zone": 4},
    {"name": "Woodford", "id": "940GZZLUWOF", "zone": 4},
    {"name": "Buckhurst Hill", "id": "940GZZLUBKH", "zone": 5},
    {"name": "Loughton", "id": "940GZZLULGN", "zone": 6},
    {"name": "Debden", "id": "940GZZLUDBN", "zone": 6},
    {"name": "Theydon Bois", "id": "940GZZLUTHB", "zone": 6},
    {"name": "Epping", "id": "940GZZLUEPG", "zone": 6},
]

# Ealing Broadway branch stations
EALING_STATIONS = [
    {"name": "Ealing Broadway", "id": "940GZZLUEBY", "zone": 3},
    {"name": "West Acton", "id": "940GZZLUWTA", "zone": 3},
    {"name": "North Acton", "id": "940GZZLUNAC", "zone": 3},  # Junction point
]

# Major stations for longer dwell times
MAJOR_STATIONS = [
    'West Ruislip', 'North Acton', 'Oxford Circus', 'Tottenham Court Road',
    'Holborn', 'Bank', 'Liverpool Street', 'Stratford', 'Epping', 'Ealing Broadway'
]

# Dwell time constants
BASE_DWELL_TIME = 20  # seconds
MAJOR_STATION_DWELL = 30  # seconds


# ====================== PLATFORM CLASS ======================

class CentralPlatform(Platform    ):
        """
        Initialize Central Line NUMBAT passenger model.
        
        Args:
            pickle_file: Path to preprocessed pickle file
            seed: Random seed for reproducibility
            seconds_per_step: Seconds of real time per simulation step
            passenger_scale: Scale factor for passenger demand (0.5 = 50% of normal)
            train_capacity: Train capacity for simulation
        """
        self.stations = CENTRAL_STATIONS + [s for s in EALING_STATIONS if s['name'] != 'North Acton']
        self.platforms = {}
        self.train_loads = {}
        self.completed_journeys = []
        self.np_random = np.random.RandomState(seed)
        self.passenger_scale = passenger_scale
        self.train_capacity = train_capacity
        
        # Time configuration
        self.time_config = SimulationTimeConfig()
        self.seconds_per_step = seconds_per_step
        self.steps_per_15min = (15 * 60) // seconds_per_step
        
        # Check if pickle file exists
        if not os.path.exists(pickle_file):
            raise FileNotFoundError(
                f"Pickle file not found: {pickle_file}\n"
                f"Please run preprocess_central.py first"
            )
        
        # Load preprocessed NUMBAT data
        with open(pickle_file, 'rb') as f:
            self.numbat_data = pickle.load(f)
        
        # Apply passenger scaling if needed
        if self.passenger_scale != 1.0:
            self._apply_passenger_scaling()
        
        # Validate loaded data
        self._validate_data()
        
        # Time tracking
        self.current_step = 0
        self.next_passenger_id = 0
        
        # Initialize platforms for both directions at each station
        for station in self.stations:
            for direction in ['eastbound', 'westbound']:
                key = f"{station['name']}_{direction}"
                self.platforms[key] = CentralPlatform(station['name'], direction)
        
        # Cache for faster lookup
        self._station_name_to_index = {s['name']: i for i, s in enumerate(CENTRAL_STATIONS)}
        
        # Special handling for Ealing branch
        self._station_name_to_index['Ealing Broadway'] = -2
        self._station_name_to_index['West Acton'] = -1
        
        # Statistics tracking
        self.stats = {
            'total_generated': 0,
            'total_boarded': 0,
            'total_alighted': 0,
            'peak_platform_size': 0,
            'passenger_scale': self.passenger_scale
        }
    
    def _apply_passenger_scaling(self):
        """Apply passenger scaling to all data in the loaded pickle."""
        # Scale station time series data
        if 'stations' in self.numbat_data:
            for station_key, station_data in self.numbat_data['stations'].items():
                if 'time_series' in station_data:
                    scaled_series = [v * self.passenger_scale for v in station_data['time_series']]
                    station_data['time_series'] = scaled_series
                if 'total_daily' in station_data:
                    station_data['total_daily'] *= self.passenger_scale
        
        # Scale O-D matrix
        if 'od_matrix' in self.numbat_data:
            for key in self.numbat_data['od_matrix']:
                self.numbat_data['od_matrix'][key] *= self.passenger_scale
        
        # Update metadata
        if 'metadata' in self.numbat_data:
            if 'total_daily_boardings' in self.numbat_data['metadata']:
                original_total = self.numbat_data['metadata']['total_daily_boardings']
                self.numbat_data['metadata']['total_daily_boardings'] = int(original_total * self.passenger_scale)
                self.numbat_data['metadata']['original_daily_boardings'] = original_total
            
            self.numbat_data['metadata']['passenger_scale'] = self.passenger_scale
    
    def _validate_data(self):
        """Validate loaded NUMBAT data and print summary."""
        line = self.numbat_data.get('line', 'Unknown')
        station_count = len(self.numbat_data.get('stations', {}))
        total_boardings = self.numbat_data.get('metadata', {}).get('total_daily_boardings', 0)
        
        print(f"  Loaded {line} line data")
        print(f"  Stations: {station_count}")
        print(f"  Total daily boardings: {total_boardings:,.0f}")
        
        if 'metadata' in self.numbat_data and self.passenger_scale != 1.0:
            original = self.numbat_data['metadata'].get('original_daily_boardings', total_boardings)
            print(f"  (Scaled from {original:,.0f} at {self.passenger_scale*100:.0f}%)")
    
    def reset(self):
        """Reset passenger model state for new simulation run."""
        self.current_step = 0
        self.next_passenger_id = 0
        self.completed_journeys.clear()
        
        for platform in self.platforms.values():
            platform.waiting_passengers.clear()
            platform.passenger_wait_times.clear()
            platform.total_boardings = 0
        
        self.train_loads.clear()
        
        self.stats = {
            'total_generated': 0,
            'total_boarded': 0,
            'total_alighted': 0,
            'peak_platform_size': 0,
            'passenger_scale': self.passenger_scale
        }
    
    def get_current_numbat_period(self) -> int:
        """Get current NUMBAT time period (0-95) based on simulation steps."""
        return self.time_config.step_to_numbat_period(self.current_step, self.seconds_per_step)
    
    def get_current_time(self) -> Tuple[int, int, int]:
        """Get current simulation time as (hour, minute, second)."""
        return self.time_config.step_to_time(self.current_step, self.seconds_per_step)
    
    def get_current_time_string(self) -> str:
        """Get current simulated time as formatted string."""
        return self.time_config.get_time_string(self.current_step, self.seconds_per_step)
    
    def generate_passengers(self, current_step: int):
        """
        Generate passengers based on NUMBAT data and current simulation time.
        
        Uses real TfL demand patterns to create passengers at each platform
        according to the time of day and historical boarding rates.
        """
        self.current_step = current_step
        
        # Get current time information
        numbat_period = self.get_current_numbat_period()
        hour, minute, _ = self.get_current_time()
        
        # Determine if peak hour
        peak_hours = self.numbat_data.get('metadata', {}).get('peak_hours', [7, 8, 9, 17, 18, 19])
        is_peak = hour in peak_hours
        
        # Generate for each platform
        for station in self.stations:
            station_name = station['name']
            
            for direction in ['eastbound', 'westbound']:
                # Get boarding rate for this station/direction/time
                boarding_rate = self._get_boarding_rate(station_name, direction, numbat_period, hour)
                
                if boarding_rate > 0:
                    # Poisson distribution for realistic arrivals
                    num_arrivals = self.np_random.poisson(boarding_rate)
                    
                    # Generate passengers
                    platform_key = f"{station_name}_{direction}"
                    for _ in range(num_arrivals):
                        destination = self._sample_destination(station_name, direction)
                        if destination:
                            passenger = Passenger(
                                origin_station=station_name,
                                destination_station=destination,
                                arrival_time=current_step,
                                expected_journey_time=self._get_expected_journey_time(
                                    station_name, destination
                                )
                            )
                            self.platforms[platform_key].add_passenger(passenger)
                            self.next_passenger_id += 1
                            self.stats['total_generated'] += 1
        
        # Track peak platform size
        total_waiting = sum(len(p.waiting_passengers) for p in self.platforms.values())
        self.stats['peak_platform_size'] = max(self.stats['peak_platform_size'], total_waiting)
    
    def _get_boarding_rate(
        self, 
        station_name: str, 
        direction: str,
        numbat_period: int, 
        hour: int
    ) -> float:
        """Get passenger boarding rate from NUMBAT data or synthetic model."""
        # Try to use NUMBAT data if available
        if self.numbat_data and 'stations' in self.numbat_data:
            station_key = f"{station_name}_{direction}"
            if station_key in self.numbat_data['stations']:
                station_data = self.numbat_data['stations'][station_key]
                if 'time_series' in station_data and numbat_period < len(station_data['time_series']):
                    # Convert from 15-min rate to per-step rate
                    passengers_per_15min = station_data['time_series'][numbat_period]
                    steps_per_15min = (15 * 60) // self.seconds_per_step
                    return passengers_per_15min / steps_per_15min
        
        # Fallback to synthetic model
        zone = next((s['zone'] for s in self.stations if s['name'] == station_name), 3)
        
        # Base rates by zone
        base_rates = {1: 0.5, 2: 0.3, 3: 0.2, 4: 0.15, 5: 0.1, 6: 0.08}
        base_rate = base_rates.get(zone, 0.2) * self.passenger_scale
        
        # Major station boost
        if station_name in MAJOR_STATIONS:
            base_rate *= 1.5
        
        # Time adjustment
        if hour in [7, 8, 9]:  # Morning peak
            base_rate *= 2.5
        elif hour in [17, 18, 19]:  # Evening peak
            base_rate *= 2.0
        elif hour < 6 or hour > 23:
            base_rate *= 0.1
        
        return base_rate
    
    def _sample_destination(self, origin: str, direction: str) -> Optional[str]:
        """Sample destination station based on O-D patterns."""
        origin_idx = self._station_name_to_index.get(origin, -999)
        
        if origin_idx == -999:
            return None
        
        # Build candidate destinations
        destinations = []
        weights = []
        
        # Special handling for Ealing branch
        if origin in ['Ealing Broadway', 'West Acton']:
            # Can only go eastbound toward main line
            if direction == 'eastbound':
                # High probability of going to central London
                central_stations = [
                    'Oxford Circus', 'Tottenham Court Road', 
                    'Bank', 'Liverpool Street', 'Stratford'
                ]
                for dest in central_stations:
                    destinations.append(dest)
                    weights.append(1.0)
        else:
            # Main line logic
            for dest_name, dest_idx in self._station_name_to_index.items():
                if dest_name in ['Ealing Broadway', 'West Acton']:
                    # Special handling for branch destinations
                    if origin == 'North Acton' and direction == 'westbound':
                        destinations.append(dest_name)
                        weights.append(0.3)  # Some trains go to Ealing
                elif (direction == 'eastbound' and dest_idx > origin_idx) or \
                     (direction == 'westbound' and dest_idx < origin_idx):
                    # Regular main line destinations
                    if dest_idx >= 0:  # Main line station
                        distance = abs(dest_idx - origin_idx)
                        weight = 1.0 / max(distance, 1) + 0.1
                        
                        # Boost major stations
                        if dest_name in MAJOR_STATIONS:
                            weight *= 2
                        
                        # Use O-D matrix if available
                        od_key = f"{origin}>{dest_name}"
                        if self.numbat_data.get('od_matrix', {}).get(od_key):
                            weight = self.numbat_data['od_matrix'][od_key]
                        
                        destinations.append(dest_name)
                        weights.append(weight)
        
        if destinations:
            weights = np.array(weights)
            weights = weights / weights.sum()
            return self.np_random.choice(destinations, p=weights)
        
        return None
    
    def _get_expected_journey_time(self, origin: str, destination: str) -> float:
        """Calculate expected journey time in seconds."""
        origin_idx = self._station_name_to_index.get(origin, 0)
        dest_idx = self._station_name_to_index.get(destination, 0)
        
        # Handle Ealing branch
        if origin_idx < 0 or dest_idx < 0:
            # Rough estimate for branch journeys
            return 45 * 60  # 45 minutes
        
        # Estimate 2 minutes per station
        stations_between = abs(dest_idx - origin_idx)
        return stations_between * 2 * 60  # seconds
    
    def process_train_at_station(
        self,
        train_id: int,
        station_name: str,
        current_step: int,
        direction: str
    ) -> Tuple[int, int, float]:
        """
        Process passenger boarding/alighting at station.
        
        Args:
            train_id: ID of train at platform
            station_name: Name of current station
            current_step: Current simulation step
            direction: Train direction (eastbound/westbound)
            
        Returns:
            Tuple of (passengers_boarding, passengers_alighting, dwell_time_steps)
        """
        # Initialize train load if needed
        if train_id not in self.train_loads:
            self.train_loads[train_id] = CentralTrainLoad(train_id)
        
        train_load = self.train_loads[train_id]
        platform_key = f"{station_name}_{direction}"
        
        if platform_key not in self.platforms:
            return 0, 0, BASE_DWELL_TIME / self.seconds_per_step
        
        platform = self.platforms[platform_key]
        
        # Get current time info
        hour, _, _ = self.get_current_time()
        is_peak = hour in [7, 8, 9, 17, 18, 19]
        
        # Process alighting
        alighting = train_load.alight_passengers(station_name, current_step)
        for passenger in alighting:
            if passenger.boarding_time is not None:
                passenger.actual_journey_time = (current_step - passenger.boarding_time) * self.seconds_per_step
            self.completed_journeys.append(passenger)
            self.stats['total_alighted'] += 1
        
        n_alighting = len(alighting)
        
        # Process boarding
        current_station_idx = self._station_name_to_index.get(station_name, 0)
        boarding = platform.board_passengers(
            train_load.available_capacity,
            current_step,
            direction,
            current_station_idx
        )
        
        train_load.board_passengers(boarding, train_id)
        self.stats['total_boarded'] += len(boarding)
        n_boarding = len(boarding)
        
        # Calculate dwell time
        base_dwell = MAJOR_STATION_DWELL if station_name in MAJOR_STATIONS else BASE_DWELL_TIME
        
        # Add time for passenger exchange (empirically derived)
        passenger_dwell = (n_boarding * 1.5) + (n_alighting * 1.0)
        
        if is_peak:
            passenger_dwell *= 1.3
        
        # Cap at maximum
        max_dwell = 60 if is_peak else 45
        total_dwell_seconds = min(base_dwell + passenger_dwell, max_dwell)
        
        # Convert to simulation steps
        dwell_steps = total_dwell_seconds / self.seconds_per_step
        
        return n_boarding, n_alighting, dwell_steps
    
    def get_metrics(self) -> Dict:
        """Calculate passenger-related performance metrics."""
        if not self.completed_journeys:
            return {
                'ejt': 0,
                'lch': 0,
                'avg_wait': 0,
                'total_carried': 0,
                'stats': self.stats
            }
        
        recent = self.completed_journeys[-500:]
        
        # Excess Journey Time (in minutes)
        excess_times = []
        for j in recent:
            if j.expected_journey_time > 0 and j.actual_journey_time > 0:
                excess = max(0, j.actual_journey_time - j.expected_journey_time) / 60
                excess_times.append(excess)
        
        ejt = np.mean(excess_times) if excess_times else 0
        
        # Lost Customer Hours
        lch = sum(excess_times) / 60 if excess_times else 0
        
        # Average platform wait time
        all_waits = []
        for p in self.platforms.values():
            all_waits.extend(p.passenger_wait_times[-100:])
        avg_wait = np.mean(all_waits) if all_waits else 0
        
        # Total carried
        total_carried = sum(tl.total_boarded for tl in self.train_loads.values())
        
        return {
            'ejt': ejt,
            'lch': lch,
            'avg_wait': avg_wait,
            'total_carried': total_carried,
            'stats': self.stats
        }
    
    def get_statistics(self) -> Dict:
        """Get current statistics for external reporting."""
        return {
            'total_served': self.stats['total_alighted'],
            'total_waiting_time': sum(
                sum(p.passenger_wait_times) for p in self.platforms.values()
            )
        }
    
    def get_status_summary(self) -> str:
        """Get formatted summary of passenger model status."""
        hour, minute, _ = self.get_current_time()
        period = self.get_current_numbat_period()
        
        total_waiting = sum(len(p.waiting_passengers) for p in self.platforms.values())
        total_on_trains = sum(len(tl.current_passengers) for tl in self.train_loads.values())
        
        return f"""
Passenger Model Status:
  Time: {hour:02d}:{minute:02d} (Period {period}/96)
  Passenger Scale: {self.passenger_scale*100:.0f}%
  Generated: {self.stats['total_generated']}
  Boarded: {self.stats['total_boarded']}
  Alighted: {self.stats['total_alighted']}
  Waiting: {total_waiting}
  On trains: {total_on_trains}
  Completed: {len(self.completed_journeys)}
  Peak platform: {self.stats['peak_platform_size']}
"""


# ====================== TEST FUNCTION ======================

def test_central_numbat_model():
    """Test the Central Line NUMBAT model."""
    print("Testing Central Line NUMBAT Model...")
    print("="*60)
    
    # Check if pickle file exists
    pickle_file = 'preprocessed/central_friday.pkl'
    if not os.path.exists(pickle_file):
        print(f"Error: {pickle_file} not found!")
        print("Please run: python preprocess_central.py")
        return
    
    # Create model
    model = CentralNUMBATPickleModel(pickle_file, passenger_scale=0.5)
    
    # Test time synchronization
    print("\nTime Synchronization Test:")
    test_steps = [0, 180, 720, 2880]
    for step in test_steps:
        model.current_step = step
        time_str = model.get_current_time_string()
        period = model.get_current_numbat_period()
        print(f"  Step {step:5d} -> {time_str} (Period {period})")
    
    # Test passenger generation
    print("\nPassenger Generation Test (100 steps):")
    for step in range(100):
        model.generate_passengers(step)
        
        if step % 20 == 0:
            total_waiting = sum(len(p.waiting_passengers) for p in model.platforms.values())
            print(f"  Step {step:3d}: {total_waiting} passengers waiting")
    
    # Test station processing
    print("\nStation Processing Test:")
    n_boarding, n_alighting, dwell = model.process_train_at_station(
        0, "Oxford Circus", 100, "eastbound"
    )
    print(f"  Oxford Circus: {n_boarding} on, {n_alighting} off, {dwell:.1f} steps dwell")
    
    # Final summary
    print(model.get_status_summary())


def main():
    """Main execution function."""
    test_central_numbat_model()


if __name__ == "__main__":
    main()
    """
    Central Line specific platform that handles Central Line routing.
    
    Manages passenger boarding with proper directional logic including
    branch line handling at North Acton junction.
    """
    
    def board_passengers(
        self, 
        train_capacity_available: int, 
        current_time: float,
        train_direction: str, 
        current_station_idx: int
    ) -> List[Passenger]:
        """
        Board passengers with Central Line station logic.
        
        Handles special cases for Ealing Broadway branch destinations.
        """
        boarding = []
        remaining = []
        
        for passenger in self.waiting_passengers:
            # Find destination station index
            passenger_dest_idx = next(
                (i for i, s in enumerate(CENTRAL_STATIONS) 
                 if s['name'] == passenger.destination_station), 
                -1
            )
            
            # Handle Ealing branch destinations
            if passenger.destination_station in ['Ealing Broadway', 'West Acton']:
                # These are special branch destinations
                correct_direction = (
                    train_direction == 'westbound' and 
                    self.station_name == 'North Acton'
                )
            else:
                # Regular main line logic
                correct_direction = (
                    (train_direction == 'eastbound' and passenger_dest_idx > current_station_idx) or
                    (train_direction == 'westbound' and passenger_dest_idx < current_station_idx)
                )
            
            # Board if correct direction and space available
            if correct_direction and len(boarding) < train_capacity_available:
                passenger.boarding_time = current_time
                wait_time = (current_time - passenger.arrival_time) * 5 / 60
                self.passenger_wait_times.append(wait_time)
                boarding.append(passenger)
                self.total_boardings += 1
            else:
                remaining.append(passenger)
        
        self.waiting_passengers = remaining
        return boarding


# ====================== MAIN MODEL CLASS ======================

class CentralNUMBATPickleModel:
    """
    Passenger model using preprocessed Central Line NUMBAT data.
    
    Integrates real TfL passenger flow data with the simulation,
    generating passengers based on actual demand patterns and
    managing their journeys through the network.
    """
    
    def __init__(
        self, 
        pickle_file: str = 'preprocessed/central_friday.pkl',
        seed: int = 42,
        seconds_per_step: int = 5,
        passenger_scale: float = 0.5,
        train_capacity: int = 1000