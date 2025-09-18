"""
Simulation Time Configuration - Synchronizes NUMBAT data with Flatland simulation
Provides centralized time management for consistent temporal mapping across the system
"""


class SimulationTimeConfig:
    """
    Central time configuration for the simulation.
    
    Manages the mapping between simulation steps and real-world time,
    ensuring proper synchronization with NUMBAT 15-minute time periods.
    """
    
    # Fundamental time unit
    SECONDS_PER_STEP = 5  # Each Flatland step = 5 seconds of real time
    
    # Derived constants
    STEPS_PER_MINUTE = 60 // SECONDS_PER_STEP  # 12 steps
    STEPS_PER_15MIN = 15 * 60 // SECONDS_PER_STEP  # 180 steps
    STEPS_PER_HOUR = 60 * 60 // SECONDS_PER_STEP  # 720 steps
    STEPS_PER_DAY = 24 * 60 * 60 // SECONDS_PER_STEP  # 17,280 steps
    
    # Simulation parameters
    START_HOUR = 5  # Start at 5 AM to match NUMBAT data (which runs 05:00-04:59)
    
    def __init__(self, seconds_per_step: int = None):
        """
        Initialize time configuration.
        
        Args:
            seconds_per_step: Override default seconds per step
        """
        if seconds_per_step:
            self.seconds_per_step = seconds_per_step
            self.steps_per_minute = 60 // seconds_per_step
            self.steps_per_15min = 15 * 60 // seconds_per_step
            self.steps_per_hour = 60 * 60 // seconds_per_step
            self.steps_per_day = 24 * 60 * 60 // seconds_per_step
        else:
            self.seconds_per_step = self.SECONDS_PER_STEP
            self.steps_per_minute = self.STEPS_PER_MINUTE
            self.steps_per_15min = self.STEPS_PER_15MIN
            self.steps_per_hour = self.STEPS_PER_HOUR
            self.steps_per_day = self.STEPS_PER_DAY
    
    @staticmethod
    def step_to_time(step: int, seconds_per_step: int = None) -> tuple:
        """
        Convert simulation step to (hour, minute, second).
        
        Args:
            step: Current simulation step
            seconds_per_step: Override default seconds per step
            
        Returns:
            Tuple of (hour, minute, second)
        """
        if seconds_per_step is None:
            seconds_per_step = SimulationTimeConfig.SECONDS_PER_STEP
            
        total_seconds = step * seconds_per_step
        hours = (total_seconds // 3600 + SimulationTimeConfig.START_HOUR) % 24
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return hours, minutes, seconds
    
    @staticmethod
    def step_to_numbat_period(step: int, seconds_per_step: int = None) -> int:
        """
        Convert simulation step to NUMBAT 15-minute period index (0-95).
        
        Args:
            step: Current simulation step
            seconds_per_step: Override default seconds per step
            
        Returns:
            NUMBAT period index (0-95)
        """
        if seconds_per_step is None:
            seconds_per_step = SimulationTimeConfig.SECONDS_PER_STEP
            
        minutes_elapsed = (step * seconds_per_step) // 60
        period = minutes_elapsed // 15
        return period % 96  # Wrap around for multi-day simulations
    
    @staticmethod
    def get_time_string(step: int, seconds_per_step: int = None) -> str:
        """
        Get formatted time string for a given step.
        
        Args:
            step: Current simulation step
            seconds_per_step: Override default seconds per step
            
        Returns:
            Formatted time string "HH:MM:SS"
        """
        hour, minute, second = SimulationTimeConfig.step_to_time(step, seconds_per_step)
        return f"{hour:02d}:{minute:02d}:{second:02d}"
    
    @staticmethod
    def validate_time_sync():
        """
        Validate that simulation time matches NUMBAT periods correctly.
        
        Returns:
            True if all tests pass, False otherwise
        """
        print("Validating time synchronization...")
        test_cases = [
            (0, 0, 0, "05:00:00"),      # Step 0 = 5:00 AM = Period 0
            (180, 1, 15, "05:15:00"),    # Step 180 = 5:15 AM = Period 1
            (720, 4, 60, "06:00:00"),    # Step 720 = 6:00 AM = Period 4
            (2880, 16, 240, "09:00:00"), # Step 2880 = 9:00 AM = Period 16 (peak)
            (8640, 48, 720, "17:00:00"), # Step 8640 = 5:00 PM = Period 48 (peak)
        ]
        
        all_passed = True
        for step, expected_period, expected_minutes, expected_time in test_cases:
            period = SimulationTimeConfig.step_to_numbat_period(step)
            minutes = (step * SimulationTimeConfig.SECONDS_PER_STEP) // 60
            time_str = SimulationTimeConfig.get_time_string(step)
            
            if period != expected_period:
                print(f"✗ Step {step}: expected period {expected_period}, got {period}")
                all_passed = False
            elif minutes != expected_minutes:
                print(f"✗ Step {step}: expected {expected_minutes} min, got {minutes}")
                all_passed = False
            elif time_str != expected_time:
                print(f"✗ Step {step}: expected {expected_time}, got {time_str}")
                all_passed = False
            else:
                print(f"✓ Step {step:4d} = {time_str} = Period {period}")
        
        return all_passed


# Preset configurations for different simulation speeds
SIMULATION_MODES = {
    'FAST': {
        'seconds_per_step': 30,  # Each step = 30 seconds
        'steps_per_day': 2880,    # Full day in 2880 steps
        'description': 'Fast mode for quick testing (30 sec/step)'
    },
    'STANDARD': {
        'seconds_per_step': 5,    # Each step = 5 seconds
        'steps_per_day': 17280,   # Full day in 17280 steps
        'description': 'Standard mode (5 sec/step) - Default'
    },
    'DETAILED': {
        'seconds_per_step': 1,    # Each step = 1 second
        'steps_per_day': 86400,   # Full day in 86400 steps
        'description': 'Detailed mode for precise simulation (1 sec/step)'
    }
}


def main():
    """Run validation tests"""
    print("Testing SimulationTimeConfig...")
    print("="*60)
    
    if SimulationTimeConfig.validate_time_sync():
        print("\n✓ All time synchronization tests passed!")
    else:
        print("\n✗ Some tests failed - check time mapping!")
    
    print("\nSimulation Modes Available:")
    for mode_name, mode_config in SIMULATION_MODES.items():
        print(f"  {mode_name}: {mode_config['description']}")
        print(f"    - Steps per day: {mode_config['steps_per_day']:,}")


if __name__ == "__main__":
    main()