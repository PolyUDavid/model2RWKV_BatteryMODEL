"""
Battery Management Data Generator - Physics-Based Simulation
============================================================

Model 2: Battery SOC/SOH/Thermal Prediction
Architecture: RWKV (Receptance Weighted Key Value)

This generator creates realistic battery behavior data based on:
1. Electrochemical model (simplified Doyle-Fuller-Newman)
2. Thermal dynamics (heat generation + dissipation)
3. Aging/degradation model (cycle-based SOH)
4. Realistic operating conditions (EV usage patterns)

Author: NOK KO
Date: 2026-01-28
Version: 1.0
"""

import numpy as np
import json
from typing import Dict, List, Tuple
import random

class BatteryDataGenerator:
    """
    Physics-based battery simulator for EV applications
    
    Key Physical Models:
    1. SOC Dynamics: Based on coulomb counting with efficiency
    2. SOH Degradation: Cycle-based capacity fade
    3. Thermal Model: Heat generation + cooling
    4. Voltage Model: Open-circuit voltage + IR drop
    """
    
    def __init__(self, seed: int = 42):
        """Initialize generator with physical constants"""
        np.random.seed(seed)
        random.seed(seed)
        
        # Battery specifications (typical EV Li-ion)
        self.NOMINAL_CAPACITY = 75.0  # kWh (typical EV battery)
        self.NOMINAL_VOLTAGE = 400.0  # V (typical EV pack)
        self.MAX_CHARGE_CURRENT = 150.0  # A (DC fast charging)
        self.MAX_DISCHARGE_CURRENT = 300.0  # A (peak power)
        
        # Thermal parameters
        self.THERMAL_MASS = 150.0  # kg (battery mass)
        self.SPECIFIC_HEAT = 1000.0  # J/(kg·K)
        self.COOLING_COEFF = 50.0  # W/K (cooling system)
        self.AMBIENT_TEMP_MEAN = 25.0  # °C
        
        # Degradation parameters (from literature)
        self.CYCLE_FADE_RATE = 0.00008  # capacity loss per cycle
        self.CALENDAR_FADE_RATE = 0.00002  # per day
        self.TEMP_ACCEL_FACTOR = 0.0005  # per °C above 25°C
        
        # Efficiency parameters
        self.CHARGE_EFFICIENCY = 0.95
        self.DISCHARGE_EFFICIENCY = 0.98
        self.INTERNAL_RESISTANCE = 0.05  # Ohms
        
    def generate_dataset(self, num_samples: int = 30000) -> List[Dict]:
        """
        Generate complete training dataset
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            List of samples, each containing features and targets
        """
        print(f"Generating {num_samples} battery samples...")
        print("=" * 60)
        
        dataset = []
        
        for i in range(num_samples):
            if (i + 1) % 5000 == 0:
                print(f"Progress: {i+1}/{num_samples} samples ({(i+1)/num_samples*100:.1f}%)")
            
            sample = self._generate_single_sample()
            dataset.append(sample)
        
        print(f"\n✓ Generated {len(dataset)} samples")
        
        # Validation
        self._validate_dataset(dataset)
        
        return dataset
    
    def _generate_single_sample(self) -> Dict:
        """Generate a single realistic battery sample"""
        
        # ===== INITIAL STATE (t=0) =====
        
        # Current SOC (0-100%)
        soc_current = np.random.uniform(10.0, 95.0)
        
        # Cycle count (aging indicator)
        cycle_count = np.random.exponential(scale=400.0)  # Most batteries are young
        cycle_count = min(cycle_count, 2000.0)  # Cap at 2000 cycles
        
        # Current SOH (degraded capacity)
        soh_current = self._calculate_soh(cycle_count, soc_current)
        
        # Current temperature (°C)
        ambient_temp = np.random.normal(self.AMBIENT_TEMP_MEAN, 10.0)
        ambient_temp = np.clip(ambient_temp, -10.0, 45.0)
        
        # Battery temperature starts near ambient (with some offset from previous use)
        temp_offset = np.random.uniform(-5.0, 15.0)
        battery_temp_current = ambient_temp + temp_offset
        battery_temp_current = np.clip(battery_temp_current, 0.0, 60.0)
        
        # ===== OPERATING CONDITIONS =====
        
        # Current (A): positive=charging, negative=discharging
        # Biased toward discharging (EV usage pattern)
        if np.random.random() < 0.3:  # 30% chance charging
            current = np.random.uniform(20.0, self.MAX_CHARGE_CURRENT)
        else:  # 70% discharging
            current = -np.random.uniform(10.0, self.MAX_DISCHARGE_CURRENT)
        
        # Power demand (kW)
        voltage = self._calculate_voltage(soc_current, current)
        power_kw = abs(voltage * current / 1000.0)
        
        # Time step (seconds) - various durations
        time_step = np.random.choice([60, 120, 300, 600, 1800])  # 1min to 30min
        
        # Driving conditions (affects load)
        drive_mode = np.random.choice(['eco', 'normal', 'sport', 'idle'])
        drive_mode_encoded = {'eco': 0, 'normal': 1, 'sport': 2, 'idle': 3}[drive_mode]
        
        # Weather condition (affects thermal)
        weather = np.random.choice([0, 1, 2, 3])  # 0=clear, 1=rain, 2=hot, 3=cold
        weather_temp_impact = {0: 0.0, 1: -3.0, 2: 8.0, 3: -12.0}[weather]
        ambient_temp += weather_temp_impact
        
        # ===== PHYSICS SIMULATION (t -> t+Δt) =====
        
        # 1. SOC Change (Coulomb counting)
        capacity_ah = (self.NOMINAL_CAPACITY * 1000.0 / self.NOMINAL_VOLTAGE) * (soh_current / 100.0)
        
        if current > 0:  # Charging
            efficiency = self.CHARGE_EFFICIENCY
        else:  # Discharging
            efficiency = self.DISCHARGE_EFFICIENCY
        
        delta_soc = (current * time_step / 3600.0) / capacity_ah * 100.0 * efficiency
        soc_next = np.clip(soc_current + delta_soc, 0.0, 100.0)
        
        # 2. Thermal Dynamics
        # Heat generation: I²R + reaction heat
        heat_gen_joule = (current ** 2) * self.INTERNAL_RESISTANCE * time_step
        heat_gen_reaction = abs(power_kw * 1000.0) * 0.05 * time_step  # 5% inefficiency
        total_heat = heat_gen_joule + heat_gen_reaction
        
        # Heat dissipation: cooling system + ambient
        temp_diff = battery_temp_current - ambient_temp
        heat_dissipated = self.COOLING_COEFF * temp_diff * time_step
        
        # Temperature change
        net_heat = total_heat - heat_dissipated
        delta_temp = net_heat / (self.THERMAL_MASS * self.SPECIFIC_HEAT)
        battery_temp_next = battery_temp_current + delta_temp
        battery_temp_next = np.clip(battery_temp_next, 0.0, 70.0)
        
        # 3. SOH Degradation (very slow, accumulates over cycles)
        # Cycle increment
        delta_cycle = abs(delta_soc) / 100.0  # Full cycle = 100% throughput
        
        # Temperature acceleration
        temp_accel = max(0, battery_temp_current - 25.0) * self.TEMP_ACCEL_FACTOR
        
        # Capacity fade
        fade = (self.CYCLE_FADE_RATE + temp_accel) * delta_cycle * 100.0
        soh_next = soh_current - fade
        soh_next = max(soh_next, 60.0)  # Minimum 60% (battery EOL)
        
        # 4. Remaining Capacity (kWh)
        remaining_capacity_kwh = self.NOMINAL_CAPACITY * (soc_next / 100.0) * (soh_next / 100.0)
        
        # 5. Voltage prediction
        voltage_next = self._calculate_voltage(soc_next, current)
        
        # 6. Power capability (kW)
        max_discharge_power = voltage_next * self.MAX_DISCHARGE_CURRENT / 1000.0 * (soh_next / 100.0)
        max_charge_power = voltage_next * self.MAX_CHARGE_CURRENT / 1000.0
        
        # 7. Safe operating check
        temp_safe = 1.0 if battery_temp_next < 50.0 else 0.0
        soc_safe = 1.0 if 10.0 < soc_next < 90.0 else 0.0
        
        # ===== CONSTRUCT SAMPLE =====
        
        sample = {
            # Input features (11 features)
            'soc_current_percent': float(soc_current),
            'battery_temp_current_celsius': float(battery_temp_current),
            'current_ampere': float(current),
            'voltage_volt': float(voltage),
            'ambient_temp_celsius': float(ambient_temp),
            'cycle_count': float(cycle_count),
            'soh_current_percent': float(soh_current),
            'power_kw': float(power_kw),
            'time_step_seconds': float(time_step),
            'drive_mode': int(drive_mode_encoded),
            'weather_condition': int(weather),
            
            # Target predictions (5 targets)
            'soc_next_percent': float(soc_next),
            'battery_temp_next_celsius': float(battery_temp_next),
            'soh_next_percent': float(soh_next),
            'remaining_capacity_kwh': float(remaining_capacity_kwh),
            'voltage_next_volt': float(voltage_next),
            
            # Derived metrics (for analysis)
            'soc_change_percent': float(delta_soc),
            'temp_change_celsius': float(delta_temp),
            'soh_degradation_percent': float(fade),
            'max_discharge_power_kw': float(max_discharge_power),
            'is_safe_temp': int(temp_safe),
            'is_safe_soc': int(soc_safe),
        }
        
        return sample
    
    def _calculate_soh(self, cycle_count: float, soc: float) -> float:
        """
        Calculate State of Health based on cycle count and usage
        
        Based on literature: Li-ion batteries lose ~0.008% per cycle
        """
        # Cycle-based degradation
        cycle_fade = cycle_count * self.CYCLE_FADE_RATE * 100.0
        
        # Calendar aging (assume 1 year = 365 days)
        calendar_fade = (cycle_count / 2.0) * self.CALENDAR_FADE_RATE * 100.0  # Rough estimate
        
        # Stress factor (deep discharge = more stress)
        if soc < 20.0:
            stress_factor = 1.5
        elif soc > 80.0:
            stress_factor = 1.2
        else:
            stress_factor = 1.0
        
        total_fade = (cycle_fade + calendar_fade) * stress_factor
        soh = 100.0 - total_fade
        
        return max(soh, 60.0)  # Minimum 60% SOH
    
    def _calculate_voltage(self, soc: float, current: float) -> float:
        """
        Calculate terminal voltage based on OCV and IR drop
        
        OCV (Open Circuit Voltage) varies with SOC
        """
        # Simplified OCV curve (typical Li-ion)
        # OCV ranges from ~3.0V to 4.2V per cell
        # Pack has ~96 cells in series (400V nominal)
        
        cells_series = 96
        
        if soc < 10.0:
            ocv_per_cell = 3.0 + (soc / 10.0) * 0.2
        elif soc < 90.0:
            ocv_per_cell = 3.2 + ((soc - 10.0) / 80.0) * 0.8
        else:
            ocv_per_cell = 4.0 + ((soc - 90.0) / 10.0) * 0.2
        
        ocv = ocv_per_cell * cells_series
        
        # IR drop (V = OCV - I*R for discharge, V = OCV + I*R for charge)
        if current < 0:  # Discharging
            voltage = ocv - abs(current) * self.INTERNAL_RESISTANCE
        else:  # Charging
            voltage = ocv + current * self.INTERNAL_RESISTANCE
        
        return max(voltage, 250.0)  # Minimum safe voltage
    
    def _validate_dataset(self, dataset: List[Dict]):
        """Validate generated dataset for physical correctness"""
        print("\n" + "=" * 60)
        print("Dataset Validation")
        print("=" * 60)
        
        soc_current = [s['soc_current_percent'] for s in dataset]
        soc_next = [s['soc_next_percent'] for s in dataset]
        soh_current = [s['soh_current_percent'] for s in dataset]
        soh_next = [s['soh_next_percent'] for s in dataset]
        temp_current = [s['battery_temp_current_celsius'] for s in dataset]
        temp_next = [s['battery_temp_next_celsius'] for s in dataset]
        capacity = [s['remaining_capacity_kwh'] for s in dataset]
        
        print(f"\n✓ SOC Range: {min(soc_current):.1f}% - {max(soc_current):.1f}%")
        print(f"  SOC Next: {min(soc_next):.1f}% - {max(soc_next):.1f}%")
        print(f"  Mean SOC: {np.mean(soc_current):.1f}% → {np.mean(soc_next):.1f}%")
        
        print(f"\n✓ SOH Range: {min(soh_current):.1f}% - {max(soh_current):.1f}%")
        print(f"  SOH Next: {min(soh_next):.1f}% - {max(soh_next):.1f}%")
        print(f"  Mean SOH: {np.mean(soh_current):.1f}% → {np.mean(soh_next):.1f}%")
        
        print(f"\n✓ Temperature: {min(temp_current):.1f}°C - {max(temp_current):.1f}°C")
        print(f"  Temp Next: {min(temp_next):.1f}°C - {max(temp_next):.1f}°C")
        print(f"  Mean Temp: {np.mean(temp_current):.1f}°C → {np.mean(temp_next):.1f}°C")
        
        print(f"\n✓ Capacity: {min(capacity):.1f} - {max(capacity):.1f} kWh")
        print(f"  Mean Capacity: {np.mean(capacity):.1f} kWh")
        
        # Check for violations
        violations = 0
        for s in dataset:
            if not (0 <= s['soc_next_percent'] <= 100):
                violations += 1
            if not (60 <= s['soh_next_percent'] <= 100):
                violations += 1
            if not (0 <= s['battery_temp_next_celsius'] <= 70):
                violations += 1
        
        if violations == 0:
            print(f"\n✅ All {len(dataset)} samples pass physical constraints!")
        else:
            print(f"\n⚠️  {violations} constraint violations detected")
        
        # Statistics
        avg_soc_change = np.mean([abs(s['soc_change_percent']) for s in dataset])
        avg_temp_change = np.mean([abs(s['temp_change_celsius']) for s in dataset])
        
        print(f"\n📊 Statistics:")
        print(f"  Avg SOC change: {avg_soc_change:.2f}%")
        print(f"  Avg Temp change: {avg_temp_change:.2f}°C")
        print(f"  Samples with charging: {sum(1 for s in dataset if s['current_ampere'] > 0)} ({sum(1 for s in dataset if s['current_ampere'] > 0)/len(dataset)*100:.1f}%)")
        print(f"  Samples with discharging: {sum(1 for s in dataset if s['current_ampere'] < 0)} ({sum(1 for s in dataset if s['current_ampere'] < 0)/len(dataset)*100:.1f}%)")


def main():
    """Main execution"""
    print("=" * 60)
    print("Battery Management Data Generator")
    print("Model 2: RWKV Architecture")
    print("=" * 60)
    
    # Initialize generator
    generator = BatteryDataGenerator(seed=42)
    
    # Generate dataset
    dataset = generator.generate_dataset(num_samples=30000)
    
    # Save to JSON
    output_path = "../training_data/battery_training_data.json"
    print(f"\n💾 Saving to {output_path}...")
    
    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"✅ Saved {len(dataset)} samples")
    
    # File size
    import os
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"📦 File size: {size_mb:.1f} MB")
    
    print("\n" + "=" * 60)
    print("✅ Data generation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
