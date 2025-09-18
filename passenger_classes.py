"""
Passenger Classes - Core data structures for passenger simulation
Provides passenger, platform, and train load tracking for London Underground simulation
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Passenger:
    """
    Individual passenger with journey tracking.
    
    Attributes:
        origin_station: Station where passenger begins journey
        destination_station: Target station for passenger
        arrival_time: Simulation step when passenger arrived at platform
        boarding_time: Step when passenger boarded train
        alighting_time: Step when passenger left train
        journey_complete: Whether journey has been completed
        train_id: ID of train carrying passenger
        expected_journey_time: Expected journey duration in seconds
        actual_journey_time: Actual journey duration in seconds
    """
    origin_station: str
    destination_station: str
    arrival_time: float
    boarding_time: Optional[float] = None
    alighting_time: Optional[float] = None
    journey_complete: bool = False
    train_id: Optional[int] = None
    expected_journey_time: float = 0.0
    actual_journey_time: float = 0.0


@dataclass
class Platform:
    """
    Platform with passenger queue management.
    
    Manages waiting passengers and tracks platform statistics
    for a specific station and direction.
    """
    station_name: str
    direction: str
    waiting_passengers: List[Passenger] = field(default_factory=list)
    total_arrivals: int = 0
    total_boardings: int = 0
    passenger_wait_times: List[float] = field(default_factory=list)
    
    def add_passenger(self, passenger: Passenger):
        """Add a passenger to the platform queue"""
        self.waiting_passengers.append(passenger)
        self.total_arrivals += 1
    
    def board_passengers(
        self, 
        train_capacity_available: int, 
        current_time: float,
        train_direction: str, 
        current_station_idx: int
    ) -> List[Passenger]:
        """
        Board passengers onto a train.
        
        Args:
            train_capacity_available: Available space on train
            current_time: Current simulation time step
            train_direction: Direction of train (eastbound/westbound)
            current_station_idx: Index of current station
            
        Returns:
            List of passengers who boarded
            
        Note:
            This base implementation is typically overridden by 
            line-specific platform classes for proper routing.
        """
        boarding = []
        remaining = []
        
        for passenger in self.waiting_passengers:
            if len(boarding) < train_capacity_available:
                passenger.boarding_time = current_time
                wait_time = (current_time - passenger.arrival_time) * 5 / 60
                self.passenger_wait_times.append(wait_time)
                boarding.append(passenger)
                self.total_boardings += 1
            else:
                remaining.append(passenger)
        
        self.waiting_passengers = remaining
        return boarding


@dataclass
class TrainLoad:
    """
    Base train passenger load tracking.
    
    Manages passengers currently on a train and provides
    capacity calculations and load statistics.
    """
    train_id: int
    current_passengers: List[Passenger] = field(default_factory=list)
    capacity: int = 300  # Default seated capacity
    crush_capacity: int = 500  # Default crush capacity
    total_boarded: int = 0
    total_alighted: int = 0
    
    @property
    def occupancy(self) -> float:
        """Occupancy as percentage of seated capacity"""
        return len(self.current_passengers) / self.capacity if self.capacity > 0 else 0
    
    @property
    def crush_occupancy(self) -> float:
        """Occupancy as percentage of crush capacity"""
        return len(self.current_passengers) / self.crush_capacity if self.crush_capacity > 0 else 0
    
    @property
    def available_capacity(self) -> int:
        """Available space - allows boarding up to crush capacity"""
        return max(0, self.crush_capacity - len(self.current_passengers))
    
    @property
    def load_factor(self) -> str:
        """
        Descriptive load factor based on occupancy.
        
        Returns:
            String describing crowding level from "Light" to "Crush"
        """
        occupancy_pct = self.occupancy * 100
        
        if occupancy_pct < 50:
            return "Light"
        elif occupancy_pct < 80:
            return "Moderate"
        elif occupancy_pct < 100:
            return "Busy"
        elif occupancy_pct < 120:
            return "Crowded"
        elif occupancy_pct < 150:
            return "Very Crowded"
        else:
            return "Crush"
    
    def board_passengers(self, passengers: List[Passenger], train_id: int):
        """
        Board passengers onto train.
        
        Args:
            passengers: List of passengers to board
            train_id: ID of this train
        """
        for p in passengers:
            p.train_id = train_id
        self.current_passengers.extend(passengers)
        self.total_boarded += len(passengers)
    
    def alight_passengers(self, station_name: str, current_time: float) -> List[Passenger]:
        """
        Process passenger alighting at station.
        
        Args:
            station_name: Name of current station
            current_time: Current simulation time step
            
        Returns:
            List of passengers who alighted
        """
        alighting = [p for p in self.current_passengers if p.destination_station == station_name]
        
        for p in alighting:
            p.alighting_time = current_time
            p.journey_complete = True
        
        self.current_passengers = [p for p in self.current_passengers if p.destination_station != station_name]
        self.total_alighted += len(alighting)
        
        return alighting


# ====================== LINE-SPECIFIC TRAIN CLASSES ======================

class JubileeTrainLoad(TrainLoad):
    """
    Jubilee Line 1996 stock - 7-car train.
    
    Specifications based on actual London Underground rolling stock.
    """
    def __init__(self, train_id: int):
        super().__init__(train_id)
        self.capacity = 436  # Actual seated capacity
        self.crush_capacity = 1200  # Actual crush capacity
        self.stock_type = "1996 Stock"
        self.cars = 7


class CentralTrainLoad(TrainLoad):
    """
    Central Line 1992 stock - 8-car train.
    
    Specifications based on actual London Underground rolling stock.
    """
    def __init__(self, train_id: int):
        super().__init__(train_id)
        self.capacity = 272  # Actual seated capacity
        self.crush_capacity = 1000  # Actual crush capacity
        self.stock_type = "1992 Stock"
        self.cars = 8


class VictoriaTrainLoad(TrainLoad):
    """
    Victoria Line 2009 stock - 8-car train.
    
    Specifications based on actual London Underground rolling stock.
    """
    def __init__(self, train_id: int):
        super().__init__(train_id)
        self.capacity = 252  # Actual seated capacity
        self.crush_capacity = 1196  # Actual crush capacity
        self.stock_type = "2009 Stock"
        self.cars = 8


class PiccadillyTrainLoad(TrainLoad):
    """
    Piccadilly Line 1973 stock - 6-car train.
    
    Specifications based on actual London Underground rolling stock.
    """
    def __init__(self, train_id: int):
        super().__init__(train_id)
        self.capacity = 246  # Actual seated capacity
        self.crush_capacity = 798  # Actual crush capacity
        self.stock_type = "1973 Stock"
        self.cars = 6


class NorthernTrainLoad(TrainLoad):
    """
    Northern Line 1995 stock - 6-car train.
    
    Specifications based on actual London Underground rolling stock.
    """
    def __init__(self, train_id: int):
        super().__init__(train_id)
        self.capacity = 246  # Actual seated capacity
        self.crush_capacity = 798  # Actual crush capacity
        self.stock_type = "1995 Stock"
        self.cars = 6


# ====================== UTILITY FUNCTIONS ======================

def calculate_dwell_time(
    n_boarding: int,
    n_alighting: int,
    is_peak: bool = False,
    is_major_station: bool = False,
    base_dwell: float = 20.0
) -> float:
    """
    Calculate dwell time based on passenger activity.
    
    Args:
        n_boarding: Number of passengers boarding
        n_alighting: Number of passengers alighting
        is_peak: Whether it's peak time
        is_major_station: Whether this is a major interchange
        base_dwell: Base dwell time in seconds
        
    Returns:
        Total dwell time in seconds
    """
    # Base dwell for major stations is longer
    if is_major_station:
        base_dwell = max(base_dwell, 30.0)
    
    # Add time for passenger exchange (empirically derived)
    passenger_dwell = (n_boarding * 1.5) + (n_alighting * 1.0)
    
    # Peak time adjustment
    if is_peak:
        passenger_dwell *= 1.3
        max_dwell = 60
    else:
        max_dwell = 45
    
    # Calculate total with cap
    total_dwell = min(base_dwell + passenger_dwell, max_dwell)
    
    return total_dwell


def get_train_load_class(line_name: str):
    """
    Get the appropriate TrainLoad class for a given line.
    
    Args:
        line_name: Name of the London Underground line
        
    Returns:
        Appropriate TrainLoad class for the line
    """
    train_classes = {
        'Jubilee': JubileeTrainLoad,
        'Central': CentralTrainLoad,
        'Victoria': VictoriaTrainLoad,
        'Piccadilly': PiccadillyTrainLoad,
        'Northern': NorthernTrainLoad
    }
    
    return train_classes.get(line_name, TrainLoad)