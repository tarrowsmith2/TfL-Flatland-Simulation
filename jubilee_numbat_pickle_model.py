"""
NUMBAT Pickle Model - Passenger simulation using preprocessed TfL NUMBAT data
Provides realistic passenger demand patterns for Jubilee Line simulation
"""

import pickle
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import os

# Import shared components
from passenger_classes import Passenger, Platform, JubileeTrainLoad
from simulation_time_config import SimulationTimeConfig


# ====================== STATION DEFINITIONS ======================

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

# Dwell time constants
BASE_DWELL_TIME = 20  # seconds
MAJOR_STATION_DWELL = 30  # seconds


# ====================== PLATFORM CLASS ======================

class JubileePlatform(Platform):
    """Jubilee Line specific platform with directional boarding logic"""
    
    def board_passengers(
        self, 
        train_capacity_available: int, 
        current_time: float,
        train_direction: str, 
        current_station_idx: int
    ) -> List[Passenger]:
        """
        Board passengers onto train with direction checking.
        
        Only boards passengers going in the correct direction.
        """
        boarding = []
        remaining = []
        
        for passenger in self.waiting_passengers:
            # Find destination index
            dest_idx = next(
                (i for i, s in enumerate(JUBILEE_STATIONS) 
                 if s['name'] == passenger.destination_station), 
                -1
            )
            
            # Check if passenger should board this train
            correct_direction = (
                (train_direction == 'eastbound' and dest_idx > current_station_idx) or
                (train_direction == 'westbound' and dest_idx < current_station_idx)
            )
            
            if correct_direction and len(boarding) < train_capacity_available:
                passenger.boarding_time = current_time
                wait_time = (current_time - passenger.arrival_time) * 5 / 60  # Convert to minutes
                self.passenger_wait_times.append(wait_time)
                boarding.append(passenger)
                self.total_boardings += 1
            else:
                remaining.append(passenger)
        
        self.waiting_passengers = remaining
        return boarding


# ====================== MAIN MODEL CLASS ======================

class NUMBATPickleModel:
    """
    Passenger model using preprocessed NUMBAT data.
    
    Integrates real TfL passenger flow data with simulation,
    supporting passenger scaling for different capacity scenarios.
    """
    
    def __init__(
        self, 
        pickle_file: str = 'preprocessed/jubilee_friday.pkl',
        seed: int = 42,
        seconds_per_step: int = 5,
        passenger_scale: float = 0.5,
        train_capacity: int = 1200
    ):
        """
        Initialize NUMBAT passenger model.
        
        Args:
            pickle_file: Path to preprocessed pickle file
            seed: Random seed for reproducibility
            seconds_per_step: Seconds of real time per simulation step
            passenger_scale: Scale factor for passenger demand (0.5 = 50% of normal)
            train_capacity: Train capacity for simulation
        """
        self.stations = JUBILEE_STATIONS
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
        
        # Check pickle file exists
        if not os.path.exists(pickle_file):
            raise FileNotFoundError(
                f"Pickle file not found: {pickle_file}\n"
                f"Please run preprocess_numbat.py first to generate the pickle files."
            )
        
        # Load preprocessed NUMBAT data
        print(f"Loading NUMBAT data from {pickle_file}...")
        with open(pickle_file, 'rb') as f:
            self.numbat_data = pickle.load(f)
        
        # Apply passenger scaling if needed
        if self.passenger_scale != 1.0:
            print(f"  Applying passenger scale: {self.passenger_scale*100:.0f}%")
            self._apply_passenger_scaling()
        
        # Validate loaded data
        self._validate_data()
        
        # Time tracking
        self.current_step = 0
        
        # Initialize platforms
        for station in self.stations:
            for direction in ['eastbound', 'westbound']:
                key = f"{station['name']}_{direction}"
                self.platforms[key] = JubileePlatform(station['name'], direction)
        
        # Cache for faster lookup
        self._station_name_to_index = {s['name']: i for i, s in enumerate(self.stations)}
        
        # Statistics tracking
        self.stats = {
            'total_generated': 0,
            'total_boarded': 0,
            'total_alighted': 0,
            'peak_platform_size': 0,
            'passenger_scale': self.passenger_scale
        }
    
    def _apply_passenger_scaling(self):
        """Apply passenger scaling to all data in the loaded pickle"""
        # Scale station time series data
        if 'stations' in self.numbat_data:
            for station_key, station_data in self.numbat_data['stations'].items():
                if 'time_series' in station_data:
                    original = station_data['time_series']
                    station_data['time_series'] = [int(val * self.passenger_scale) for val in original]
                
                if 'total_daily' in station_data:
                    station_data['total_daily'] = int(station_data['total_daily'] * self.passenger_scale)
        
        # Scale hourly data
        if 'hourly' in self.numbat_data:
            for key, hourly_data in self.numbat_data['hourly'].items():
                self.numbat_data['hourly'][key] = [int(val * self.passenger_scale) for val in hourly_data]
        
        # Scale O-D matrix
        if 'od_matrix' in self.numbat_data:
            for od_key in self.numbat_data['od_matrix']:
                self.numbat_data['od_matrix'][od_key] = int(
                    self.numbat_data['od_matrix'][od_key] * self.passenger_scale
                )
        
        # Scale alighting data
        if 'alighting' in self.numbat_data:
            for alight_key, alight_data in self.numbat_data['alighting'].items():
                if 'time_series' in alight_data:
                    original = alight_data['time_series']
                    alight_data['time_series'] = [int(val * self.passenger_scale) for val in original]
        
        # Update metadata
        if 'metadata' in self.numbat_data:
            if 'total_daily_boardings' in self.numbat_data['metadata']:
                original_total = self.numbat_data['metadata']['total_daily_boardings']
                self.numbat_data['metadata']['total_daily_boardings'] = int(original_total * self.passenger_scale)
                self.numbat_data['metadata']['original_daily_boardings'] = original_total
            
            self.numbat_data['metadata']['passenger_scale'] = self.passenger_scale
    
    def _validate_data(self):
        """Validate loaded NUMBAT data and print summary"""
        print(f"  Loaded data for {self.numbat_data.get('line', 'Unknown')} line")
        print(f"  Stations: {len(self.numbat_data.get('stations', {}))}")
        print(f"  Time periods: {self.numbat_data.get('time_periods', {}).get('count', 0)}")
        
        if 'metadata' in self.numbat_data:
            print(f"  Peak hours: {self.numbat_data['metadata'].get('peak_hours', [])}")
            
            if self.passenger_scale != 1.0:
                scaled_total = self.numbat_data['metadata'].get('total_daily_boardings', 0)
                original_total = self.numbat_data['metadata'].get('original_daily_boardings', scaled_total)
                print(f"  Total daily boardings: {scaled_total:,.0f} (scaled from {original_total:,.0f})")
            else:
                print(f"  Total daily boardings: {self.numbat_data['metadata'].get('total_daily_boardings', 0):,.0f}")
    
    def reset(self):
        """Reset passenger model state for new simulation run"""
        self.current_step = 0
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
        """Get current NUMBAT time period (0-95) based on simulation steps"""
        return self.time_config.step_to_numbat_period(self.current_step, self.seconds_per_step)
    
    def get_current_time(self) -> Tuple[int, int, int]:
        """Get current simulation time as (hour, minute, second)"""
        return self.time_config.step_to_time(self.current_step, self.seconds_per_step)
    
    def get_current_time_string(self) -> str:
        """Get current simulated time as formatted string"""
        return self.time_config.get_time_string(self.current_step, self.seconds_per_step)
    
    def generate_passengers(self, current_step: int, time_step_seconds: int = None):
        """
        Generate passengers based on NUMBAT data and current simulation time.
        
        Uses real TfL demand patterns to create passengers at each platform
        according to the time of day and historical boarding rates.
        """
        self.current_step = current_step
        
        if time_step_seconds:
            self.seconds_per_step = time_step_seconds
        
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
                # Get boarding rate (already scaled)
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
                                expected_journey_time=self._get_journey_time_steps(station_name, destination)
                            )
                            self.platforms[platform_key].add_passenger(passenger)
                            self.stats['total_generated'] += 1
        
        # Track peak platform size
        for platform in self.platforms.values():
            current_size = len(platform.waiting_passengers)
            if current_size > self.stats['peak_platform_size']:
                self.stats['peak_platform_size'] = current_size
    
    def _get_boarding_rate(
        self, 
        station_name: str, 
        direction: str,
        numbat_period: int, 
        hour: int
    ) -> float:
        """Get boarding rate from NUMBAT data with fallback strategies"""
        # Convert direction to NUMBAT format
        dir_code = 'EB' if direction == 'eastbound' else 'WB'
        
        # Try different key formats
        possible_keys = [
            f"{station_name}_{dir_code}",
            f"{station_name} {dir_code}",
            station_name
        ]
        
        for key in possible_keys:
            if key in self.numbat_data.get('stations', {}):
                station_data = self.numbat_data['stations'][key]
                
                # Get the 15-minute total (already scaled)
                if 'time_series' in station_data and numbat_period < len(station_data['time_series']):
                    period_total = station_data['time_series'][numbat_period]
                    
                    # Convert to per-step rate
                    boarding_rate = period_total / self.steps_per_15min
                    return boarding_rate
        
        # Fallback: Use hourly data
        for key in possible_keys:
            if key in self.numbat_data.get('hourly', {}):
                hourly_data = self.numbat_data['hourly'][key]
                if hour < len(hourly_data):
                    hourly_total = hourly_data[hour]
                    steps_per_hour = (60 * 60) // self.seconds_per_step
                    return hourly_total / steps_per_hour
        
        # Final fallback: Synthetic based on zone and time
        zone = next((s['zone'] for s in self.stations if s['name'] == station_name), 3)
        base_rates = {1: 0.5, 2: 0.3, 3: 0.2, 4: 0.15, 5: 0.1}
        base_rate = base_rates.get(zone, 0.2) * self.passenger_scale
        
        # Time adjustment
        if 7 <= hour <= 9 or 17 <= hour <= 19:
            base_rate *= 2  # Peak multiplier
        elif hour < 6 or hour > 23:
            base_rate *= 0.1  # Night reduction
        
        return base_rate
    
    def _sample_destination(self, origin: str, direction: str) -> Optional[str]:
        """Sample destination based on O-D flows from NUMBAT data"""
        origin_idx = self._station_name_to_index.get(origin, -1)
        if origin_idx == -1:
            return None
        
        # Build probability distribution from O-D flows
        destinations = []
        weights = []
        
        # Check O-D matrix if available
        if self.numbat_data.get('od_matrix'):
            for dest_name, dest_idx in self._station_name_to_index.items():
                # Check direction compatibility
                if direction == 'eastbound' and dest_idx > origin_idx:
                    od_key = f"{origin}>{dest_name}"
                elif direction == 'westbound' and dest_idx < origin_idx:
                    od_key = f"{origin}>{dest_name}"
                else:
                    continue
                
                # Get flow from O-D matrix
                flow = self.numbat_data['od_matrix'].get(od_key, 0)
                
                if flow > 0:
                    destinations.append(dest_name)
                    weights.append(flow)
        
        # Use O-D data if available
        if destinations and weights:
            weights = np.array(weights)
            weights = weights / weights.sum()
            return self.np_random.choice(destinations, p=weights)
        
        # Fallback: Distance-based probability
        valid_dests = []
        dest_weights = []
        
        for dest_name, dest_idx in self._station_name_to_index.items():
            if (direction == 'eastbound' and dest_idx > origin_idx) or \
               (direction == 'westbound' and dest_idx < origin_idx):
                distance = abs(dest_idx - origin_idx)
                weight = 1.0 / max(distance, 1) + 0.1
                valid_dests.append(dest_name)
                dest_weights.append(weight)
        
        if valid_dests:
            dest_weights = np.array(dest_weights)
            dest_weights = dest_weights / dest_weights.sum()
            return self.np_random.choice(valid_dests, p=dest_weights)
        
        return None
    
    def _get_journey_time_steps(self, origin: str, destination: str) -> float:
        """Get expected journey time in simulation steps"""
        origin_idx = self._station_name_to_index.get(origin, -1)
        dest_idx = self._station_name_to_index.get(destination, -1)
        
        if origin_idx == -1 or dest_idx == -1:
            return 0
        
        # Estimate 2 minutes between stations
        journey_minutes = abs(dest_idx - origin_idx) * 2
        journey_seconds = journey_minutes * 60
        journey_steps = journey_seconds / self.seconds_per_step
        
        return journey_steps
    
    def process_train_at_station(
        self, 
        train_id: int, 
        station_name: str,
        current_step: int, 
        direction: str
    ) -> Tuple[int, int, float]:
        """
        Process boarding/alighting at station.
        
        Returns:
            Tuple of (passengers_alighting, passengers_boarding, dwell_time_steps)
        """
        # Initialize train load if needed
        if train_id not in self.train_loads:
            self.train_loads[train_id] = JubileeTrainLoad(train_id)
        
        train_load = self.train_loads[train_id]
        platform_key = f"{station_name}_{direction}"
        
        if platform_key not in self.platforms:
            return 0, 0, BASE_DWELL_TIME
        
        platform = self.platforms[platform_key]
        
        # Get current time info
        hour, _, _ = self.get_current_time()
        numbat_period = self.get_current_numbat_period()
        peak_hours = self.numbat_data.get('metadata', {}).get('peak_hours', [7, 8, 9, 17, 18, 19])
        is_peak = hour in peak_hours
        
        # Process alighting
        alighting_passengers = []
        remaining_passengers = []
        
        for passenger in train_load.current_passengers:
            if passenger.destination_station == station_name:
                alighting_passengers.append(passenger)
                passenger.alighting_time = current_step
                passenger.journey_complete = True
                if passenger.boarding_time is not None:
                    actual_steps = passenger.alighting_time - passenger.boarding_time
                    passenger.actual_journey_time = actual_steps * self.seconds_per_step
                self.completed_journeys.append(passenger)
                self.stats['total_alighted'] += 1
            else:
                remaining_passengers.append(passenger)
        
        train_load.current_passengers = remaining_passengers
        train_load.total_alighted += len(alighting_passengers)
        n_alighting = len(alighting_passengers)
        
        # Process boarding
        current_station_idx = self._station_name_to_index.get(station_name, -1)
        boarding = platform.board_passengers(
            train_load.available_capacity, 
            current_step, 
            direction, 
            current_station_idx
        )
        n_boarding = len(boarding)
        train_load.board_passengers(boarding, train_id)
        self.stats['total_boarded'] += n_boarding
        
        # Calculate dwell time
        dwell_time = self._calculate_dwell_time(
            station_name, n_boarding, n_alighting, is_peak
        )
        
        return n_alighting, n_boarding, dwell_time
    
    def _calculate_dwell_time(
        self, 
        station_name: str, 
        n_boarding: int,
        n_alighting: int, 
        is_peak: bool
    ) -> float:
        """Calculate dwell time in seconds based on passenger activity"""
        # Base dwell time
        if station_name in MAJOR_STATIONS:
            base_dwell = MAJOR_STATION_DWELL if is_peak else MAJOR_STATION_DWELL - 5
        else:
            base_dwell = BASE_DWELL_TIME if is_peak else BASE_DWELL_TIME - 5
        
        # Passenger-dependent dwell
        passenger_dwell = (n_boarding * 1.5) + (n_alighting * 1.0)
        
        # Peak congestion factor
        if is_peak:
            passenger_dwell *= 1.3
        
        # Total dwell time in seconds
        total_dwell_seconds = base_dwell + passenger_dwell
        
        # Cap at maximum
        max_dwell = 60 if is_peak else 45
        total_dwell_seconds = min(total_dwell_seconds, max_dwell)
        
        # Convert to simulation steps
        dwell_steps = total_dwell_seconds / self.seconds_per_step
        
        return dwell_steps
    
    def get_metrics(self) -> Dict:
        """Calculate performance metrics"""
        if not self.completed_journeys:
            return {
                'ejt': 0,
                'lch': 0,
                'avg_wait': 0,
                'total_carried': 0,
                'stats': self.stats,
                'passenger_scale': self.passenger_scale
            }
        
        recent = self.completed_journeys[-500:]
        
        # Excess Journey Time (in minutes)
        excess_times = []
        for j in recent:
            if hasattr(j, 'actual_journey_time') and hasattr(j, 'expected_journey_time'):
                if j.expected_journey_time > 0:
                    excess_seconds = max(0, j.actual_journey_time - j.expected_journey_time)
                    excess_minutes = excess_seconds / 60
                    excess_times.append(excess_minutes)
        
        ejt = np.mean(excess_times) if excess_times else 0
        
        # Lost Customer Hours
        total_excess_minutes = sum(excess_times)
        lch = total_excess_minutes / 60
        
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
            'stats': self.stats,
            'passenger_scale': self.passenger_scale
        }
    
    def get_statistics(self) -> Dict:
        """Get current statistics for external reporting"""
        return {
            'total_served': self.stats['total_alighted'],
            'total_waiting_time': sum(
                sum(p.passenger_wait_times) for p in self.platforms.values()
            )
        }
    
    def get_status_summary(self) -> str:
        """Get formatted status summary"""
        hour, minute, _ = self.get_current_time()
        period = self.get_current_numbat_period()
        
        total_waiting = sum(len(p.waiting_passengers) for p in self.platforms.values())
        total_on_trains = sum(len(tl.current_passengers) for tl in self.train_loads.values())
        
        return f"""
NUMBAT Model Status:
  Time: {hour:02d}:{minute:02d} (Period {period}/96)
  Passenger Scale: {self.passenger_scale*100:.0f}%
  Passengers generated: {self.stats['total_generated']}
  Passengers boarded: {self.stats['total_boarded']}
  Passengers alighted: {self.stats['total_alighted']}
  Currently waiting: {total_waiting}
  Currently on trains: {total_on_trains}
  Completed journeys: {len(self.completed_journeys)}
  Peak platform size: {self.stats['peak_platform_size']}
"""


# ====================== TEST FUNCTION ======================

def test_numbat_model():
    """Test the NUMBAT model with different scaling factors"""
    print("Testing NUMBAT Pickle Model with Passenger Scaling...")
    print("="*60)
    
    # Check if pickle file exists
    pickle_file = 'preprocessed/jubilee_friday.pkl'
    if not os.path.exists(pickle_file):
        print(f"Error: {pickle_file} not found!")
        print("Please run: python preprocess_numbat.py")
        return
    
    # Test with different scales
    scales = [1.0, 0.6, 0.5]
    
    for scale in scales:
        print(f"\n{'='*40}")
        print(f"Testing with {scale*100:.0f}% passenger demand")
        print('='*40)
        
        # Create model with scaling
        model = NUMBATPickleModel(pickle_file, passenger_scale=scale)
        
        # Test time synchronization
        print("\nTime Synchronization Test:")
        test_steps = [0, 180, 720, 2880, 8640]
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
        
        # Final summary
        print(model.get_status_summary())


def main():
    """Main execution function"""
    test_numbat_model()


if __name__ == "__main__":
    main()