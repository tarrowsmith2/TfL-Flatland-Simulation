#!/usr/bin/env python3
"""
NUMBAT Preprocessing Script for Central Line
Processes TfL NUMBAT Excel files and creates pickle files for simulation
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from typing import Dict, List, Optional
import time
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')


# ====================== CONFIGURATION ======================

# Line code mappings
LINE_CODES = {
    'JUB': 'Jubilee',
    'CEN': 'Central',
    'VIC': 'Victoria',
    'PIC': 'Piccadilly',
    'DIS': 'District',
    'MET': 'Metropolitan',
    'HAM': 'Hammersmith',
    'CIR': 'Circle',
    'NTH': 'Northern',
    'BAK': 'Bakerloo',
    'WAT': 'Waterloo',
    'DLR': 'DLR',
    'ELI': 'Elizabeth'
}

# Central Line ASC station codes from TfL NUMBAT data
CENTRAL_STATION_CODES = {
    # Main line stations (West to East)
    'WRPr': 'West Ruislip',
    'RGDe': 'Ruislip Gardens',
    'SRPe': 'South Ruislip',
    'NHLn': 'Northolt',
    'GFDn': 'Greenford',
    'PVLn': 'Perivale',
    'HNLn': 'Hanger Lane',
    'NACn': 'North Acton',
    'EACn': 'East Acton',
    'WCYn': 'White City',
    'SBCe': 'Shepherds Bush',
    'HPKn': 'Holland Park',
    'NHGn': 'Notting Hill Gate',
    'QWYn': 'Queensway',
    'LGTn': 'Lancaster Gate',
    'MBAn': 'Marble Arch',
    'BNDn': 'Bond Street',
    'OXCn': 'Oxford Circus',
    'TCRn': 'Tottenham Court Road',
    'HBNn': 'Holborn',
    'CHLn': 'Chancery Lane',
    'SPUn': 'St. Pauls',
    'BNKn': 'Bank',
    'LVTn': 'Liverpool Street',
    'BNGn': 'Bethnal Green',
    'MEDn': 'Mile End',
    'STDn': 'Stratford',
    'LYNn': 'Leyton',
    'LYSn': 'Leytonstone',
    'WNSe': 'Wanstead',
    'RDBe': 'Redbridge',
    'GTSe': 'Gants Hill',
    'NFDe': 'Newbury Park',
    'BKGe': 'Barkingside',
    'FLPe': 'Fairlop',
    'HNTe': 'Hainault',
    'GRGe': 'Grange Hill',
    'CHGe': 'Chigwell',
    'RVLe': 'Roding Valley',
    'SNBn': 'Snaresbrook',
    'SWFn': 'South Woodford',
    'WFDn': 'Woodford',
    'BKHr': 'Buckhurst Hill',
    'LGNr': 'Loughton',
    'DBDr': 'Debden',
    'THBr': 'Theydon Bois',
    'EPGr': 'Epping',
    
    # Ealing Broadway branch
    'EBYe': 'Ealing Broadway',
    'WTAn': 'West Acton',
    
    # Alternative codes sometimes used
    'WRP': 'West Ruislip',
    'EPG': 'Epping',
    'EBY': 'Ealing Broadway',
    'NAC': 'North Acton',
    'STD': 'Stratford',
    'BNK': 'Bank',
    'TCR': 'Tottenham Court Road',
    'OXC': 'Oxford Circus',
    'LVT': 'Liverpool Street',
    'HBN': 'Holborn'
}

# Station lists for Central Line
CENTRAL_MAIN_STATIONS = [
    'West Ruislip', 'Ruislip Gardens', 'South Ruislip', 'Northolt',
    'Greenford', 'Perivale', 'Hanger Lane', 'North Acton',
    'East Acton', 'White City', 'Shepherds Bush', 'Holland Park',
    'Notting Hill Gate', 'Queensway', 'Lancaster Gate', 'Marble Arch',
    'Bond Street', 'Oxford Circus', 'Tottenham Court Road', 'Holborn',
    'Chancery Lane', 'St. Pauls', 'Bank', 'Liverpool Street',
    'Bethnal Green', 'Mile End', 'Stratford', 'Leyton', 'Leytonstone',
    'Snaresbrook', 'South Woodford', 'Woodford', 'Buckhurst Hill',
    'Loughton', 'Debden', 'Theydon Bois', 'Epping'
]

CENTRAL_EALING_STATIONS = ['Ealing Broadway', 'West Acton', 'North Acton']

CENTRAL_HAINAULT_STATIONS = [
    'Woodford', 'Roding Valley', 'Chigwell', 'Grange Hill', 'Hainault',
    'Fairlop', 'Barkingside', 'Newbury Park', 'Gants Hill', 
    'Redbridge', 'Wanstead', 'Leytonstone'
]

MAJOR_CENTRAL_STATIONS = [
    'Oxford Circus', 'Tottenham Court Road', 'Bank', 
    'Liverpool Street', 'Stratford', 'North Acton'
]


# ====================== HELPER FUNCTIONS ======================

def find_header_row(df_raw):
    """
    Find the row that contains the actual headers in the Excel file.
    
    Args:
        df_raw: Raw DataFrame read without headers
        
    Returns:
        Row index containing headers
    """
    for idx in range(min(10, len(df_raw))):
        row = df_raw.iloc[idx]
        row_str = ' '.join(str(x) for x in row.dropna())
        # Look for key header words
        if all(word in row_str for word in ['Station', 'Line', 'Dir']):
            return idx
    return 2  # Default fallback


def normalize_station_name(name: str, asc_code: str = None) -> str:
    """
    Normalize station name using ASC codes when possible.
    
    Args:
        name: Raw station name from data
        asc_code: ASC station code if available
        
    Returns:
        Normalized station name
    """
    if pd.isna(name):
        return ""
    
    # First check ASC code
    if asc_code and not pd.isna(asc_code):
        asc_str = str(asc_code).strip()
        if asc_str in CENTRAL_STATION_CODES:
            return CENTRAL_STATION_CODES[asc_str]
    
    # Fallback to name matching
    name = str(name).strip()
    
    # Direct mapping for known variations
    central_name_mapping = {
        "Shepherd's Bush": "Shepherds Bush",
        "Shepherds Bush": "Shepherds Bush",
        "St Pauls": "St. Pauls",
        "St Paul's": "St. Pauls",
        "St. Paul's": "St. Pauls",
        "Tottenham Court Rd": "Tottenham Court Road",
        "TCR": "Tottenham Court Road",
        "Liverpool St": "Liverpool Street",
        "Notting Hill G": "Notting Hill Gate",
        "W Ruislip": "West Ruislip",
        "S Ruislip": "South Ruislip",
        "E Acton": "East Acton",
        "W Acton": "West Acton",
        "N Acton": "North Acton",
        "S Woodford": "South Woodford",
        "W Ham": "West Ham"
    }
    
    if name in central_name_mapping:
        return central_name_mapping[name]
    
    # Check if it's a known Central Line station
    all_stations = CENTRAL_MAIN_STATIONS + CENTRAL_EALING_STATIONS + CENTRAL_HAINAULT_STATIONS
    if name in all_stations:
        return name
    
    return name


def extract_time_columns(columns):
    """
    Extract time period columns from the dataframe columns.
    
    Args:
        columns: DataFrame column names
        
    Returns:
        List of time period column names
    """
    time_columns = []
    
    for col in columns:
        col_str = str(col)
        # Look for time patterns like "0500-0515"
        if '-' in col_str and any(c.isdigit() for c in col_str):
            parts = col_str.split('-')
            if len(parts) == 2:
                try:
                    # Try to parse as time values
                    start = int(''.join(c for c in parts[0] if c.isdigit()))
                    end = int(''.join(c for c in parts[1] if c.isdigit()))
                    if 0 <= start <= 2400 and 0 <= end <= 2400:
                        time_columns.append(col)
                except:
                    pass
    
    # If no time columns found, look for numeric columns
    if not time_columns:
        metadata_cols = [
            'ID', 'NLC', 'ASC', 'Station', 'Mode', 'Line', 'Dir', 'Platform',
            'Total', 'Early', 'AM Peak', 'Midday', 'PM Peak', 'Evening', 'Late'
        ]
        for col in columns:
            if col not in metadata_cols and not str(col).startswith('Unnamed'):
                try:
                    float(str(col))
                    time_columns.append(col)
                except:
                    pass
    
    return time_columns


# ====================== MAIN PROCESSING FUNCTIONS ======================

def preprocess_single_file(excel_path: str, line_code: str = 'CEN') -> Dict:
    """
    Process a single NUMBAT Excel file for Central Line.
    
    Args:
        excel_path: Path to the NUMBAT Excel file
        line_code: Line code to extract (CEN for Central)
        
    Returns:
        Dictionary containing processed data
    """
    line_name = LINE_CODES.get(line_code, line_code)
    print(f"Processing {excel_path} for {line_name} line (code: {line_code})...")
    start_time = time.time()
    
    try:
        xl_file = pd.ExcelFile(excel_path)
    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return {}
    
    # Initialize data structure
    processed_data = {
        'line': line_name,
        'line_code': line_code,
        'source_file': Path(excel_path).name,
        'stations': {},
        'od_matrix': {},
        'time_periods': {},
        'metadata': {},
        'alighting': {},
        'hourly': {}
    }
    
    # Process Station Boarders sheet
    if 'Station_Boarders' in xl_file.sheet_names:
        print("  Extracting boarding data...")
        processed_data = process_boarding_data(xl_file, processed_data, line_code)
    
    # Process Station Alighters sheet
    if 'Station_Alighters' in xl_file.sheet_names:
        print("  Extracting alighting data...")
        processed_data = process_alighting_data(xl_file, processed_data, line_code)
    
    # Generate O-D matrix
    if processed_data['stations']:
        print("  Generating O-D matrix...")
        processed_data = generate_od_matrix(processed_data)
    
    # Calculate hourly aggregates
    if processed_data['stations']:
        print("  Creating hourly aggregates...")
        processed_data = calculate_hourly_aggregates(processed_data)
    
    # Extract metadata
    if processed_data['stations']:
        processed_data = extract_metadata(processed_data, start_time)
    
    print(f"  Processing complete in {time.time() - start_time:.1f} seconds")
    return processed_data


def process_boarding_data(xl_file, processed_data: Dict, line_code: str) -> Dict:
    """Process boarding data from Excel file"""
    try:
        # Read raw data to find header row
        df_raw = pd.read_excel(xl_file, 'Station_Boarders', header=None)
        header_row = find_header_row(df_raw)
        print(f"    Using header row: {header_row}")
        
        # Read with correct header
        boarders_df = pd.read_excel(xl_file, 'Station_Boarders', header=header_row)
        
        # Filter for specific line
        if 'Line' in boarders_df.columns:
            line_boarders = boarders_df[boarders_df['Line'] == line_code]
            print(f"    Found {len(line_boarders)} rows for line {line_code}")
        else:
            print("    Warning: No 'Line' column found")
            return processed_data
        
        if line_boarders.empty:
            print(f"    No data found for line code '{line_code}'")
            return processed_data
        
        # Get time columns
        time_columns = extract_time_columns(boarders_df.columns)
        print(f"    Found {len(time_columns)} time columns")
        
        # Store time periods
        processed_data['time_periods']['slots'] = time_columns[:96]
        processed_data['time_periods']['count'] = min(len(time_columns), 96)
        
        # Process each station
        stations_data = {}
        for _, row in line_boarders.iterrows():
            station_raw = row.get('Station', '')
            asc_code = row.get('ASC', '')
            station = normalize_station_name(station_raw, asc_code)
            
            if not station:
                continue
            
            # Determine direction
            direction_raw = row.get('Dir', 'EB')
            if direction_raw in ['EB', 'NB', 'IB']:
                direction = 'eastbound'
            elif direction_raw in ['WB', 'SB', 'OB']:
                direction = 'westbound'
            else:
                direction = 'eastbound' if 'E' in direction_raw.upper() else 'westbound'
            
            # Extract time series data
            time_series = []
            for col in time_columns[:96]:
                try:
                    val = float(row[col]) if col in row.index and pd.notna(row[col]) else 0.0
                except:
                    val = 0.0
                time_series.append(val)
            
            # Ensure we have 96 periods
            while len(time_series) < 96:
                time_series.append(0.0)
            time_series = time_series[:96]
            
            # Store station data
            key = f"{station}_{direction}"
            stations_data[key] = {
                'station': station,
                'asc_code': asc_code,
                'direction': direction,
                'total_daily': float(row.get('Total', sum(time_series))),
                'time_series': time_series
            }
        
        processed_data['stations'] = stations_data
        print(f"    Processed {len(stations_data)} station-direction pairs")
        
    except Exception as e:
        print(f"    Error processing Station_Boarders: {e}")
    
    return processed_data


def process_alighting_data(xl_file, processed_data: Dict, line_code: str) -> Dict:
    """Process alighting data from Excel file"""
    try:
        df_raw = pd.read_excel(xl_file, 'Station_Alighters', header=None)
        header_row = find_header_row(df_raw)
        
        alighters_df = pd.read_excel(xl_file, 'Station_Alighters', header=header_row)
        
        if 'Line' in alighters_df.columns:
            line_alighters = alighters_df[alighters_df['Line'] == line_code]
        else:
            return processed_data
        
        # Get time columns from already processed data
        time_columns = processed_data.get('time_periods', {}).get('slots', [])
        if not time_columns:
            time_columns = extract_time_columns(alighters_df.columns)
        
        alighting_data = {}
        for _, row in line_alighters.iterrows():
            station_raw = row.get('Station', '')
            asc_code = row.get('ASC', '')
            station = normalize_station_name(station_raw, asc_code)
            
            if not station:
                continue
            
            # Determine direction
            direction_raw = row.get('Dir', 'EB')
            if direction_raw in ['EB', 'NB', 'IB']:
                direction = 'eastbound'
            elif direction_raw in ['WB', 'SB', 'OB']:
                direction = 'westbound'
            else:
                direction = 'eastbound' if 'E' in direction_raw.upper() else 'westbound'
            
            # Extract time series
            time_series = []
            for col in time_columns[:96]:
                try:
                    val = float(row[col]) if col in row.index and pd.notna(row[col]) else 0.0
                except:
                    val = 0.0
                time_series.append(val)
            
            while len(time_series) < 96:
                time_series.append(0.0)
            time_series = time_series[:96]
            
            key = f"{station}_{direction}_alight"
            alighting_data[key] = {
                'station': station,
                'direction': direction,
                'total_daily': float(row.get('Total', sum(time_series))),
                'time_series': time_series
            }
        
        processed_data['alighting'] = alighting_data
        print(f"    Processed {len(alighting_data)} alighting records")
        
    except Exception as e:
        print(f"    Warning: Could not process alighting data: {e}")
    
    return processed_data


def generate_od_matrix(processed_data: Dict) -> Dict:
    """Generate simplified O-D matrix for Central Line"""
    od_matrix = {}
    
    # Get unique station names
    all_stations = list(set(s['station'] for s in processed_data['stations'].values()))
    
    # Create distance-based O-D flows
    for origin in all_stations:
        for dest in all_stations:
            if origin != dest:
                # Check if both are main line stations
                if origin in CENTRAL_MAIN_STATIONS and dest in CENTRAL_MAIN_STATIONS:
                    origin_idx = CENTRAL_MAIN_STATIONS.index(origin)
                    dest_idx = CENTRAL_MAIN_STATIONS.index(dest)
                    distance = abs(dest_idx - origin_idx)
                    
                    # Base flow inversely proportional to distance
                    base_flow = max(100, 1000 / (1 + distance))
                    
                    # Boost for major stations
                    if dest in MAJOR_CENTRAL_STATIONS:
                        base_flow *= 2
                    
                    od_key = f"{origin}>{dest}"
                    od_matrix[od_key] = base_flow
    
    processed_data['od_matrix'] = od_matrix
    print(f"    Generated {len(od_matrix)} O-D pairs")
    return processed_data


def calculate_hourly_aggregates(processed_data: Dict) -> Dict:
    """Calculate hourly aggregates from 15-minute data"""
    hourly_data = {}
    
    for station_key, data in processed_data['stations'].items():
        hourly = []
        time_series = data['time_series']
        
        # Group 15-minute slots into hours (4 slots per hour)
        for hour in range(24):
            start_idx = hour * 4
            end_idx = min(start_idx + 4, len(time_series))
            
            if start_idx < len(time_series):
                hour_total = sum(time_series[start_idx:end_idx])
                hourly.append(hour_total)
            else:
                hourly.append(0)
        
        hourly_data[station_key] = hourly
    
    processed_data['hourly'] = hourly_data
    return processed_data


def extract_metadata(processed_data: Dict, start_time: float) -> Dict:
    """Extract metadata and summary statistics"""
    # Calculate peak hours
    total_by_hour = [0] * 24
    for hourly in processed_data.get('hourly', {}).values():
        if len(hourly) == 24:
            for h in range(24):
                total_by_hour[h] += hourly[h]
    
    threshold = np.mean(total_by_hour) * 1.5 if any(total_by_hour) else 0
    peak_hours = [h for h in range(24) if total_by_hour[h] > threshold]
    
    if not peak_hours:
        peak_hours = [7, 8, 9, 17, 18, 19]  # Default peak hours
    
    processed_data['metadata'] = {
        'processing_time': time.time() - start_time,
        'station_count': len(set(s['station'] for s in processed_data['stations'].values())),
        'total_daily_boardings': sum(s['total_daily'] for s in processed_data['stations'].values()),
        'peak_hours': peak_hours,
        'time_slots': processed_data['time_periods']['count'],
        'stations_found': sorted(list(set(s['station'] for s in processed_data['stations'].values())))
    }
    
    return processed_data


# ====================== MAIN EXECUTION ======================

def preprocess_all_files(data_dir: str = ".", output_dir: str = "preprocessed"):
    """
    Process all NUMBAT files for Central Line and save as pickles.
    
    Args:
        data_dir: Directory containing NUMBAT Excel files
        output_dir: Directory to save preprocessed pickle files
        
    Returns:
        Dictionary of processing results
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # File mapping
    files_to_process = {
        'monday': 'NBT23MON_outputs.xlsx',
        'tuesday': 'NBT23TWT_outputs.xlsx',
        'wednesday': 'NBT23TWT_outputs.xlsx',  # Midweek file
        'thursday': 'NBT23TWT_outputs.xlsx',    # Midweek file
        'friday': 'NBT23FRI_outputs.xlsx',
        'saturday': 'NBT23SAT_outputs.xlsx',
        'sunday': 'NBT23SUN_outputs.xlsx'
    }
    
    results = {}
    
    for day_name, file_name in files_to_process.items():
        file_path = data_path / file_name
        
        if not file_path.exists():
            print(f"✗ File not found: {file_path}")
            continue
        
        print(f"\nProcessing {day_name} data from {file_name}")
        
        try:
            # Process Central line
            processed = preprocess_single_file(str(file_path), line_code='CEN')
            
            if not processed or not processed.get('stations'):
                print(f"  ✗ No Central line data extracted")
                continue
            
            # Save as pickle
            output_file = output_path / f"central_{day_name}.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(processed, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            print(f"  ✓ Saved central_{day_name}.pkl")
            
            # Create summary text file
            create_summary_file(output_path, day_name, file_name, processed)
            
            # Store results
            results[f"central_{day_name}"] = {
                'stations': processed['metadata']['station_count'],
                'daily_boardings': processed['metadata']['total_daily_boardings'],
                'file_size': output_file.stat().st_size / 1024 / 1024,
                'stations_found': processed['metadata'].get('stations_found', [])
            }
            
        except Exception as e:
            print(f"  ✗ Error processing Central line: {e}")
            import traceback
            traceback.print_exc()
    
    # Save overall summary
    if results:
        summary_file = output_path / "central_preprocessing_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    print_final_summary(output_path, results)
    
    return results


def create_summary_file(output_path: Path, day_name: str, file_name: str, processed: Dict):
    """Create a summary text file for preprocessed data"""
    summary_file = output_path / f"central_{day_name}_summary.txt"
    
    with open(summary_file, 'w') as f:
        f.write(f"Central Line NUMBAT Data Summary - {day_name.capitalize()}\n")
        f.write("="*60 + "\n\n")
        f.write(f"Source file: {file_name}\n")
        f.write(f"Stations: {processed['metadata']['station_count']}\n")
        f.write(f"Total daily boardings: {processed['metadata']['total_daily_boardings']:,.0f}\n")
        f.write(f"Peak hours: {processed['metadata']['peak_hours']}\n")
        f.write(f"Time slots: {processed['metadata']['time_slots']}\n\n")
        
        # Calculate top stations
        f.write("Top 10 Stations by Total Boardings:\n")
        station_totals = []
        for key, data in processed['stations'].items():
            if '_eastbound' in key:
                station_name = data['station']
                eb_total = data['total_daily']
                wb_key = key.replace('_eastbound', '_westbound')
                wb_total = processed['stations'].get(wb_key, {}).get('total_daily', 0)
                station_totals.append((station_name, eb_total + wb_total))
        
        station_totals.sort(key=lambda x: x[1], reverse=True)
        for i, (station, total) in enumerate(station_totals[:10], 1):
            f.write(f"  {i:2d}. {station:30s} {total:10,.0f}\n")
        
        f.write(f"\nAll stations found ({len(processed['metadata']['stations_found'])}):\n")
        for station in processed['metadata']['stations_found']:
            f.write(f"  - {station}\n")
    
    print(f"  ✓ Saved summary to {summary_file.name}")


def print_final_summary(output_path: Path, results: Dict):
    """Print final processing summary"""
    print(f"\n{'='*60}")
    print("CENTRAL LINE PREPROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Output directory: {output_path.absolute()}")
    print(f"Files created: {len(results)}")
    
    if results:
        print("\nSummary:")
        for key, info in results.items():
            print(f"  {key}:")
            print(f"    Stations: {info['stations']}")
            print(f"    Daily boardings: {info['daily_boardings']:,.0f}")
            print(f"    File size: {info['file_size']:.1f} MB")


def verify_central_preprocessing(pickle_file: str):
    """
    Verify a preprocessed Central Line pickle file.
    
    Args:
        pickle_file: Path to pickle file to verify
    """
    with open(pickle_file, 'rb') as f:
        data = pickle.load(f)
    
    print(f"\nVerifying {pickle_file}")
    print("="*60)
    print(f"Line: {data.get('line', 'Unknown')} (code: {data.get('line_code', 'Unknown')})")
    print(f"Source: {data.get('source_file', 'Unknown')}")
    print(f"Stations: {len(data.get('stations', {}))}")
    print(f"Time periods: {data.get('time_periods', {}).get('count', 0)}")
    
    if 'metadata' in data:
        print(f"Peak hours: {data['metadata'].get('peak_hours', [])}")
        print(f"Total daily boardings: {data['metadata'].get('total_daily_boardings', 0):,.0f}")
        
        # Check for key stations
        stations_found = data['metadata'].get('stations_found', [])
        if stations_found:
            print(f"\nStations found ({len(stations_found)}):")
            key_stations = [
                'West Ruislip', 'North Acton', 'Oxford Circus', 
                'Bank', 'Liverpool Street', 'Stratford', 'Epping',
                'Ealing Broadway'
            ]
            for station in key_stations:
                if station in stations_found:
                    print(f"  ✓ {station}")
                else:
                    print(f"  ✗ {station} (not found)")
    
    # Sample station data
    if data.get('stations'):
        print("\nSample station data:")
        # Try to find Oxford Circus as example
        oxford_keys = [k for k in data['stations'].keys() if 'Oxford Circus' in k]
        if oxford_keys:
            sample_key = oxford_keys[0]
        else:
            sample_key = list(data['stations'].keys())[0]
        
        sample = data['stations'][sample_key]
        print(f"  Station: {sample['station']} ({sample['direction']})")
        print(f"  ASC code: {sample.get('asc_code', 'N/A')}")
        print(f"  Total daily: {sample['total_daily']:,.0f}")
        print(f"  Time series length: {len(sample['time_series'])}")
        
        # Show peak hour data
        if len(sample['time_series']) >= 36:
            morning_peak = sum(sample['time_series'][28:36])  # 7-9 AM
            evening_peak = sum(sample['time_series'][68:76])  # 5-7 PM
            print(f"  Morning peak (7-9 AM): {morning_peak:,.0f}")
            print(f"  Evening peak (5-7 PM): {evening_peak:,.0f}")


def main():
    """Main execution function"""
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "verify" and len(sys.argv) > 2:
            verify_central_preprocessing(sys.argv[2])
        else:
            # Process specific directory
            preprocess_all_files(sys.argv[1])
    else:
        print("Starting Central Line NUMBAT preprocessing...")
        print("="*60)
        print("This will create pickle files for Central Line from NUMBAT Excel files\n")
        
        # Process current directory by default
        results = preprocess_all_files()
        
        if results:
            print("\n" + "="*60)
            print("NEXT STEPS")
            print("="*60)
            print("1. Verify a file:")
            print("   python preprocess_central.py verify preprocessed/central_friday.pkl")
            print("\n2. Use in simulation:")
            print("   from central import CentralLineEnvironment")
            print("   env = CentralLineEnvironment(")
            print("       enable_passengers=True,")
            print("       passenger_model_type='numbat',")
            print("       numbat_pickle='preprocessed/central_friday.pkl'")
            print("   )")
        else:
            print("\nNo files were processed. Check that:")
            print("1. NUMBAT Excel files are in current directory")
            print("2. Files contain 'CEN' line code data")
            print("3. The file structure matches expected format")


if __name__ == "__main__":
    main()