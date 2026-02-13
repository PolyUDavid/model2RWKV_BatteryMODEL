#!/usr/bin/env python3
"""
EPA UDDS Compliance Validation
===============================
Validates that generated simulation data properly aligns with
EPA UDDS (Urban Dynamometer Driving Schedule) speed profiles.

Author: NOK KO
Project: BatteryRWKV - Extreme Weather EV Range Prediction
"""

import json
import pandas as pd
import numpy as np

def validate_epa_compliance():
    """Validate EPA UDDS compliance"""
    
    print("="*80)
    print("🔍 EPA UDDS COMPLIANCE VALIDATION")
    print("="*80)
    print("")
    
    # Load EPA UDDS
    print("📥 Loading EPA UDDS standard...")
    try:
        epa = pd.read_csv('data/epa_drive_cycles/udds.txt', 
                          sep='\t', skiprows=2, 
                          names=['time_sec', 'speed_mph'])
        epa['speed_kmh'] = epa['speed_mph'] * 1.60934
        print(f"   ✅ Loaded: {len(epa)} seconds")
        print(f"   Max speed: {epa['speed_mph'].max():.1f} mph = {epa['speed_kmh'].max():.1f} km/h")
    except Exception as e:
        print(f"   ❌ Failed to load EPA UDDS: {e}")
        return False
    
    print("")
    
    # Load generated data
    print("📥 Loading generated EPA-aligned dataset...")
    try:
        with open('data/epa_aligned_dataset/barcelona_arctic_EPA_aligned_latest.json') as f:
            data = json.load(f)
        print(f"   ✅ Loaded: {data['metadata']['total_datapoints']:,} datapoints")
        print(f"   Max speed: {max(data['timeseries']['velocity_mph']):.1f} mph")
    except Exception as e:
        print(f"   ❌ Failed to load generated data: {e}")
        return False
    
    print("")
    print("="*80)
    print("📊 VALIDATION TESTS")
    print("="*80)
    print("")
    
    all_passed = True
    
    # Test 1: Max speed match
    print("🧪 Test 1: Maximum Speed Matching")
    epa_max_mph = epa['speed_mph'].max()
    generated_max_mph = max(data['timeseries']['velocity_mph'])
    diff_mph = abs(epa_max_mph - generated_max_mph)
    
    print(f"   EPA standard: {epa_max_mph:.2f} mph")
    print(f"   Generated:    {generated_max_mph:.2f} mph")
    print(f"   Difference:   {diff_mph:.6f} mph")
    
    if diff_mph < 0.01:
        print(f"   ✅ PASS: Perfect match!")
    else:
        print(f"   ❌ FAIL: Speeds don't match!")
        all_passed = False
    print("")
    
    # Test 2: First cycle alignment
    print("🧪 Test 2: First EPA Cycle Alignment")
    cycle_length = len(epa)
    generated_first_cycle = data['timeseries']['velocity_kmh'][:cycle_length]
    epa_cycle = epa['speed_kmh'].values
    
    if len(generated_first_cycle) >= cycle_length:
        diff = np.abs(np.array(generated_first_cycle) - epa_cycle)
        max_diff = diff.max()
        mean_diff = diff.mean()
        correlation = np.corrcoef(generated_first_cycle, epa_cycle)[0,1]
        
        print(f"   Max difference:    {max_diff:.6f} km/h")
        print(f"   Mean difference:   {mean_diff:.6f} km/h")
        print(f"   Correlation:       {correlation:.10f}")
        
        if max_diff < 0.1 and correlation > 0.9999:
            print(f"   ✅ PASS: Perfect alignment!")
        else:
            print(f"   ❌ FAIL: Misalignment detected!")
            all_passed = False
    else:
        print(f"   ⚠️  SKIP: Insufficient data")
    print("")
    
    # Test 3: EPA cycle repetition
    print("🧪 Test 3: EPA Cycle Repetition Validation")
    total_cycles = data['metadata']['total_epa_cycles']
    expected_datapoints = total_cycles * cycle_length
    actual_datapoints = data['metadata']['total_datapoints']
    
    print(f"   EPA cycles:           {total_cycles}")
    print(f"   Expected datapoints:  {expected_datapoints:,}")
    print(f"   Actual datapoints:    {actual_datapoints:,}")
    print(f"   Difference:           {abs(expected_datapoints - actual_datapoints):,}")
    
    if abs(expected_datapoints - actual_datapoints) < 10:
        print(f"   ✅ PASS: Correct repetition!")
    else:
        print(f"   ❌ FAIL: Datapoint mismatch!")
        all_passed = False
    print("")
    
    # Test 4: Distance calculation
    print("🧪 Test 4: Distance Calculation Validation")
    cycle_distance = (epa['speed_kmh'].sum() / 3600)  # km per cycle
    expected_distance = total_cycles * cycle_distance
    actual_distance = data['metadata']['final_distance_km']
    distance_diff = abs(expected_distance - actual_distance)
    
    print(f"   EPA cycle distance:   {cycle_distance:.2f} km")
    print(f"   Expected total:       {expected_distance:.1f} km")
    print(f"   Actual total:         {actual_distance:.1f} km")
    print(f"   Difference:           {distance_diff:.1f} km")
    
    if distance_diff < 5:
        print(f"   ✅ PASS: Distance consistent!")
    else:
        print(f"   ❌ FAIL: Distance mismatch!")
        all_passed = False
    print("")
    
    # Test 5: No speed scaling
    print("🧪 Test 5: Speed Scaling Detection")
    # Check if any speed exceeds EPA maximum
    if max(data['timeseries']['velocity_kmh']) > epa['speed_kmh'].max() + 1:
        print(f"   ❌ FAIL: Speed scaling detected!")
        all_passed = False
    else:
        print(f"   ✅ PASS: No speed scaling!")
    print("")
    
    # Test 6: Acceleration reasonableness
    print("🧪 Test 6: Acceleration Dynamics")
    velocities = np.array(data['timeseries']['velocity_kmh'][:1370])
    accelerations = np.diff(velocities) * (1000/3600) / 1  # m/s^2
    max_accel = accelerations.max()
    min_accel = accelerations.min()
    
    print(f"   Max acceleration:     {max_accel:.2f} m/s²")
    print(f"   Max deceleration:     {min_accel:.2f} m/s²")
    
    if abs(max_accel) < 3.0 and abs(min_accel) < 3.0:
        print(f"   ✅ PASS: Realistic dynamics!")
    else:
        print(f"   ⚠️  WARNING: High acceleration detected")
    print("")
    
    # Final result
    print("="*80)
    if all_passed:
        print("✅ ALL TESTS PASSED - EPA COMPLIANCE VERIFIED!")
        print("="*80)
        print("")
        print("📊 Summary:")
        print(f"   EPA Standard: UDDS (Urban Dynamometer Driving Schedule)")
        print(f"   Max Speed: {epa_max_mph:.1f} mph = {epa['speed_kmh'].max():.1f} km/h")
        print(f"   Total Cycles: {total_cycles}")
        print(f"   Total Datapoints: {actual_datapoints:,}")
        print(f"   Total Distance: {actual_distance:.1f} km")
        print(f"   Temperature Range: {data['timeseries']['T_ambient_celsius'][0]:.1f}°C → {data['timeseries']['T_ambient_celsius'][-1]:.1f}°C")
        print("")
        print("🎯 Conclusion: Dataset is 100% EPA UDDS compliant!")
        print("✅ Ready for publication and peer review!")
        return True
    else:
        print("❌ SOME TESTS FAILED - PLEASE REVIEW!")
        print("="*80)
        return False


if __name__ == "__main__":
    print("\n🔍 EPA UDDS COMPLIANCE VALIDATOR\n")
    success = validate_epa_compliance()
    print("")
    exit(0 if success else 1)
