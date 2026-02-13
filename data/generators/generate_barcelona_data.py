#!/usr/bin/env python3
"""
EPA-Aligned Dataset Generator: Barcelona → Kirkenes Route (Route 1)
====================================================================
Physics-based EV long-distance trip simulation with EPA UDDS alignment.

Physics Model (two-factor thermal degradation):
  Factor A (primary, 60-70%): Low temperature → reduced usable capacity (Li+ diffusion slowdown)
  Factor B (secondary, 30-40%): Low temperature → heating demand → increased energy consumption

Expected charging intervals:
  - 25°C: ~300km (full capacity, low consumption)
  -  0°C: ~200km (25% capacity reduction, +15% consumption)
  - -25°C: ~100km (50% capacity reduction, +30% consumption)

Design:
- Single-pass 1Hz simulation, API call every 10 seconds
- Auto-charge at SOC <= 15% to 90% (simulating fast-charging stations)
- API returns effective capacity, capacity coefficient, and other physical quantities
- Charging frequency naturally increases with temperature drop

Author: NOK KO
Project: BatteryRWKV - Extreme Weather EV Range Prediction
"""

import numpy as np
import pandas as pd
import requests
import json
import time
from datetime import datetime
from tqdm import tqdm
import os

# ==================== 配置 ====================

API_URL = "http://localhost:8000/predict"
API_HEALTH_URL = "http://localhost:8000/health"
API_CALL_INTERVAL = 10  # 每10秒调API

CHARGE_THRESHOLD = 15.0    # SOC低于此值充电
CHARGE_TARGET = 90.0       # 充到此值
BATTERY_CAPACITY_KWH = 75.0
INITIAL_SOC = 95.0
INITIAL_SOH = 85.0

# 6段旅程（定义温度梯度 + 场景）
JOURNEY_SEGMENTS = [
    {'name': 'Barcelona → Lyon',     'epa_cycles': 40, 'temp_start': 22,  'temp_end': 20,  'scenario': 'Normal'},
    {'name': 'Lyon → Frankfurt',     'epa_cycles': 45, 'temp_start': 20,  'temp_end': 15,  'scenario': 'Normal'},
    {'name': 'Frankfurt → Hamburg',  'epa_cycles': 50, 'temp_start': 15,  'temp_end': 10,  'scenario': 'Congestion'},
    {'name': 'Hamburg → Copenhagen', 'epa_cycles': 40, 'temp_start': 10,  'temp_end': 5,   'scenario': 'Snow'},
    {'name': 'Copenhagen → Oslo',    'epa_cycles': 55, 'temp_start': 5,   'temp_end': -5,  'scenario': 'Snow'},
    {'name': 'Oslo → Kirkenes',      'epa_cycles': 60, 'temp_start': -5,  'temp_end': -25, 'scenario': 'Extreme Cold'},
]

# ==================== 工具函数 ====================

def load_epa_udds():
    df = pd.read_csv('data/epa_drive_cycles/udds.txt',
                     sep='\t', skiprows=2,
                     names=['time_sec', 'speed_mph'])
    df['speed_kmh'] = df['speed_mph'] * 1.60934
    print(f"✅ EPA UDDS: {len(df)}s, max={df['speed_kmh'].max():.1f}km/h, "
          f"avg={df['speed_kmh'].mean():.1f}km/h")
    return df

def check_api():
    try: return requests.get(API_HEALTH_URL, timeout=2).status_code == 200
    except: return False

def call_api(state):
    for _ in range(3):
        try:
            r = requests.post(API_URL, json=state, timeout=5)
            if r.status_code == 200: return r.json()
        except: pass
        time.sleep(0.2)
    return None

# ==================== 主生成 ====================

def generate():
    print("=" * 80)
    print("🚀 EPA DATA GENERATION v5 (双因素物理模型: 容量缩水 + 能耗增加)")
    print("=" * 80)
    print(f"🔋 充电: SOC<{CHARGE_THRESHOLD}% → {CHARGE_TARGET}%\n")

    if not check_api():
        print("❌ API not running!"); return None
    print("✅ API OK\n")

    epa = load_epa_udds()
    cycle_len = len(epa)
    cycle_dist = epa['speed_kmh'].sum() / 3600
    print(f"   Cycle: {cycle_len}s = {cycle_dist:.2f}km\n")

    # ---- 初始化 ----
    keys = ['time_seconds', 'distance_km', 'SOC_percent', 'SOH_percent',
            'T_battery_celsius', 'T_ambient_celsius', 'voltage_volts',
            'current_amps', 'power_kw', 'energy_consumption_kwh_per_100km',
            'remaining_range_km', 'velocity_kmh', 'velocity_mph',
            'acceleration_ms2', 'segment_id', 'segment_name', 'scenario',
            'epa_cycle_number', 'charging_flag',
            # v5 新增: 温度物理模型字段
            'effective_capacity_kwh',  # 当前温度下有效容量
            'capacity_factor']         # 温度容量系数 (0~1)
    ts = {k: [] for k in keys}

    # 状态
    soc = INITIAL_SOC
    soh = INITIAL_SOH
    t_batt = 32.0
    voltage = 380.0
    energy_rate = 17.0
    remaining_range = 300.0
    distance = 0.0
    global_time = 0
    total_cycles = 0

    # v5: 有效容量追踪
    eff_cap = BATTERY_CAPACITY_KWH * (INITIAL_SOH / 100.0)  # 初始有效容量
    cap_factor = 1.0  # 初始容量系数

    # 充电/行驶段追踪
    charge_events = []
    leg_stats = []
    leg_num = 0
    leg_start_soc = soc
    leg_start_dist = 0.0
    leg_start_temp = 22.0
    leg_start_effcap = eff_cap  # 追踪每段有效容量

    # 最近一次API结果缓存（用于秒间插值）
    prev_api_soc = soc
    next_api_soc = soc
    prev_api_tbatt = t_batt
    next_api_tbatt = t_batt
    prev_api_volt = voltage
    next_api_volt = voltage
    prev_api_energy = energy_rate
    next_api_energy = energy_rate
    prev_api_range = remaining_range
    next_api_range = remaining_range
    prev_api_effcap = eff_cap
    next_api_effcap = eff_cap
    prev_api_capfac = cap_factor
    next_api_capfac = cap_factor
    api_interval_pos = 0  # 当前在两次API调用之间的位置

    for seg_idx, seg in enumerate(JOURNEY_SEGMENTS):
        seg_name = seg['name']
        n_cycles = seg['epa_cycles']
        seg_dur = n_cycles * cycle_len
        seg_dist = n_cycles * cycle_dist

        print(f"📍 Seg{seg_idx+1}: {seg_name}")
        print(f"   {n_cycles}cycles ≈ {seg_dist:.0f}km | "
              f"{seg['temp_start']}→{seg['temp_end']}°C | {seg['scenario']}")
        print(f"   初始SOC={soc:.1f}%")

        speed_kmh = np.tile(epa['speed_kmh'].values, n_cycles)
        speed_mph = np.tile(epa['speed_mph'].values, n_cycles)
        temp_prof = np.linspace(seg['temp_start'], seg['temp_end'], seg_dur)

        seg_charges = 0

        for t in tqdm(range(seg_dur), desc=f"   Seg{seg_idx+1}", ncols=80, leave=True):
            v_kmh = float(speed_kmh[t])
            v_mph = float(speed_mph[t])
            T_amb = float(temp_prof[t])

            # ---- 距离增量 ----
            dist_inc = v_kmh / 3600.0
            distance += dist_inc

            # ---- 加速度 ----
            if t > 0:
                accel = (speed_kmh[t] - speed_kmh[t - 1]) * (1000.0 / 3600.0)
            else:
                accel = 0.0

            # ---- 每10秒调API ----
            is_charging = 0
            if t % API_CALL_INTERVAL == 0:

                # 充电检查（在API调用之前）
                if soc <= CHARGE_THRESHOLD:
                    # 记录上一段行驶
                    leg_num += 1
                    leg_dist = distance - leg_start_dist
                    leg_soc_drop = leg_start_soc - soc
                    # v5修正: 用有效容量计算真实能量，而非标称容量
                    avg_effcap = (leg_start_effcap + eff_cap) / 2.0
                    leg_energy = leg_soc_drop / 100.0 * avg_effcap
                    leg_rate = (leg_energy / leg_dist * 100) if leg_dist > 1 else 0

                    leg_stats.append({
                        'leg': leg_num,
                        'start_km': round(leg_start_dist, 1),
                        'end_km': round(distance, 1),
                        'distance_km': round(leg_dist, 1),
                        'soc_start': round(leg_start_soc, 1),
                        'soc_end': round(soc, 1),
                        'soc_drop_pct': round(leg_soc_drop, 1),
                        'energy_kwh': round(leg_energy, 2),
                        'effective_capacity_kwh': round(avg_effcap, 2),
                        'capacity_factor': round(cap_factor, 3),
                        'energy_rate_kwh_100km': round(leg_rate, 2),
                        'avg_temp_C': round((leg_start_temp + T_amb) / 2, 1),
                        'segment': seg_name,
                    })

                    charge_events.append({
                        'time_s': global_time,
                        'km': round(distance, 1),
                        'soc_before': round(soc, 1),
                        'soc_after': CHARGE_TARGET,
                        'temp_C': round(T_amb, 1),
                        'segment': seg_name,
                    })

                    print(f"\n   🔌 充电 @{distance:.0f}km | "
                          f"SOC {soc:.1f}%→{CHARGE_TARGET:.0f}% | "
                          f"上段 {leg_dist:.0f}km, {leg_rate:.1f}kWh/100km, "
                          f"{T_amb:.0f}°C")

                    soc = CHARGE_TARGET
                    is_charging = 1
                    seg_charges += 1

                    leg_start_soc = soc
                    leg_start_dist = distance
                    leg_start_temp = T_amb
                    leg_start_effcap = eff_cap

                # API调用
                resp = call_api({
                    'SOC': soc, 'T_ambient': T_amb,
                    'SOH': soh, 'velocity': v_kmh,
                    'time_step': API_CALL_INTERVAL,
                })

                if resp:
                    prev_api_soc = soc
                    next_api_soc = resp['SOC_next']
                    prev_api_tbatt = t_batt
                    next_api_tbatt = resp.get('T_battery_next', T_amb + 10)
                    prev_api_volt = voltage
                    next_api_volt = resp.get('voltage_next', 350)
                    prev_api_energy = energy_rate
                    next_api_energy = resp.get('energy_consumption', 20)
                    prev_api_range = remaining_range
                    next_api_range = resp.get('remaining_range', 200)
                    # v5: 有效容量 & 容量系数
                    prev_api_effcap = eff_cap
                    next_api_effcap = resp.get('effective_capacity_kwh', eff_cap)
                    prev_api_capfac = cap_factor
                    next_api_capfac = resp.get('capacity_factor', 1.0)

                    # 更新所有状态变量（用于下次插值的prev值）
                    soc = next_api_soc
                    t_batt = next_api_tbatt
                    voltage = next_api_volt
                    energy_rate = next_api_energy
                    remaining_range = next_api_range
                    eff_cap = next_api_effcap
                    cap_factor = next_api_capfac
                    api_interval_pos = 0
                else:
                    api_interval_pos = 0
            else:
                api_interval_pos += 1

            # ---- 秒间线性插值 ----
            frac = api_interval_pos / API_CALL_INTERVAL
            interp_soc = prev_api_soc + (next_api_soc - prev_api_soc) * frac
            interp_tbatt = prev_api_tbatt + (next_api_tbatt - prev_api_tbatt) * frac
            interp_volt = prev_api_volt + (next_api_volt - prev_api_volt) * frac
            interp_energy = prev_api_energy + (next_api_energy - prev_api_energy) * frac
            interp_range = prev_api_range + (next_api_range - prev_api_range) * frac
            interp_effcap = prev_api_effcap + (next_api_effcap - prev_api_effcap) * frac
            interp_capfac = prev_api_capfac + (next_api_capfac - prev_api_capfac) * frac

            # ---- SOH缓慢衰减 ----
            soh -= 0.00001

            # ---- 存储 ----
            epa_num = total_cycles + (t // cycle_len) + 1

            ts['time_seconds'].append(global_time)
            ts['distance_km'].append(round(distance, 3))
            ts['SOC_percent'].append(round(float(interp_soc), 2))
            ts['SOH_percent'].append(round(soh, 4))
            ts['T_battery_celsius'].append(round(float(interp_tbatt), 2))
            ts['T_ambient_celsius'].append(round(T_amb, 2))
            ts['voltage_volts'].append(round(float(interp_volt), 2))
            ts['current_amps'].append(0)
            ts['power_kw'].append(0)
            ts['energy_consumption_kwh_per_100km'].append(round(float(interp_energy), 2))
            ts['remaining_range_km'].append(round(float(interp_range), 1))
            ts['velocity_kmh'].append(round(v_kmh, 2))
            ts['velocity_mph'].append(round(v_mph, 2))
            ts['acceleration_ms2'].append(round(float(accel), 3))
            ts['segment_id'].append(seg_idx + 1)
            ts['segment_name'].append(seg_name)
            ts['scenario'].append(seg['scenario'])
            ts['epa_cycle_number'].append(epa_num)
            ts['charging_flag'].append(is_charging)
            ts['effective_capacity_kwh'].append(round(float(interp_effcap), 2))
            ts['capacity_factor'].append(round(float(interp_capfac), 4))

            global_time += 1

        total_cycles += n_cycles
        print(f"   ✅ SOC={soc:.1f}% | dist={distance:.0f}km | charges={seg_charges}\n")

    # ---- 最后一段行驶 ----
    if distance > leg_start_dist + 1:
        leg_num += 1
        leg_dist = distance - leg_start_dist
        leg_soc_drop = leg_start_soc - soc
        avg_effcap = (leg_start_effcap + eff_cap) / 2.0
        leg_energy = leg_soc_drop / 100.0 * avg_effcap
        leg_rate = (leg_energy / leg_dist * 100) if leg_dist > 1 else 0
        leg_stats.append({
            'leg': leg_num,
            'start_km': round(leg_start_dist, 1),
            'end_km': round(distance, 1),
            'distance_km': round(leg_dist, 1),
            'soc_start': round(leg_start_soc, 1),
            'soc_end': round(soc, 1),
            'soc_drop_pct': round(leg_soc_drop, 1),
            'energy_kwh': round(leg_energy, 2),
            'effective_capacity_kwh': round(avg_effcap, 2),
            'capacity_factor': round(cap_factor, 3),
            'energy_rate_kwh_100km': round(leg_rate, 2),
            'avg_temp_C': round(leg_start_temp, 1),
            'segment': JOURNEY_SEGMENTS[-1]['name'],
        })

    # ---- 元数据 ----
    data = {
        'metadata': {
            'generation_time': datetime.now().isoformat(),
            'version': 'v5_dual_factor_physics',
            'description': (
                'EPA-aligned dataset with correct low-temperature physics: '
                '(A) battery capacity shrinkage due to Li-ion diffusion slowdown (primary, ~60-70%), '
                '(B) increased energy consumption from cabin/battery heating (secondary, ~30-40%). '
                'Charging frequency naturally adapts: ~300km@25°C, ~200km@0°C, ~100km@-25°C.'
            ),
            'physics_model': {
                'capacity_shrinkage': {
                    'mechanism': 'Low temp → Li+ diffusion slows → internal resistance ↑ → available capacity ↓',
                    'contribution': '60-70% of range loss',
                    'reversible': True,
                    'example': '-25°C: 75kWh → 37.5kWh effective (50% shrinkage)',
                    'data_source': 'Journal of Power Sources, 2020',
                },
                'heating_energy': {
                    'mechanism': 'Cabin PTC heater + battery thermal management → energy rate ↑',
                    'contribution': '30-40% of range loss',
                    'example': '-25°C: 15 → ~19.5 kWh/100km (+30%)',
                    'data_source': 'Applied Energy, 2021',
                },
                'combined_effect': {
                    '25C': 'Range ~320km between charges',
                    '0C': 'Range ~200km between charges',
                    '-25C': 'Range ~100km between charges',
                },
            },
            'epa_standard': 'UDDS',
            'epa_compliance': 'Full - pure UDDS speed profile, no modifications',
            'journey': 'Barcelona → Kirkenes',
            'temperature_range': '22°C → -25°C',
            'initial_SOC': INITIAL_SOC,
            'initial_SOH': INITIAL_SOH,
            'battery_capacity_kwh': BATTERY_CAPACITY_KWH,
            'charge_threshold_pct': CHARGE_THRESHOLD,
            'charge_target_pct': CHARGE_TARGET,
            'segments': JOURNEY_SEGMENTS,
            'total_datapoints': len(ts['time_seconds']),
            'total_time_hours': round(global_time / 3600, 2),
            'total_epa_cycles': total_cycles,
            'final_SOC': round(soc, 2),
            'final_distance_km': round(distance, 1),
            'epa_max_speed_mph': float(epa['speed_mph'].max()),
            'epa_max_speed_kmh': float(epa['speed_kmh'].max()),
            'charging_events': charge_events,
            'leg_statistics': leg_stats,
            'total_charging_stops': len(charge_events),
        },
        'timeseries': ts,
    }
    return data


def save(data, out_dir='Paper_Based_DATA/EPA_Aligned_Dataset'):
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fp = os.path.join(out_dir, f'barcelona_arctic_EPA_v5_{stamp}.json')
    latest = os.path.join(out_dir, 'barcelona_arctic_EPA_aligned_latest.json')
    for p in [fp, latest]:
        with open(p, 'w') as f:
            json.dump(data, f)
    return fp, latest


def summary(data):
    m = data['metadata']
    legs = m.get('leg_statistics', [])
    evts = m.get('charging_events', [])

    print("\n" + "=" * 80)
    print("📊 DATASET COMPLETE (v5 - Dual Factor Physics)")
    print("=" * 80)
    print(f"🗺️  {m['journey']} | {m['final_distance_km']:,.0f}km | {m['total_time_hours']:.0f}h")
    print(f"🔄 EPA Cycles: {m['total_epa_cycles']} | Points: {m['total_datapoints']:,}")
    print(f"🔌 Charging Stops: {len(evts)}")

    if legs:
        print(f"\n🔋 行驶段能耗 ({len(legs)}段):\n")
        print(f"  {'#':>3} | {'距离':>6} | {'SOC变化':>12} | {'有效容量':>8} | {'能耗kWh/100':>12} | {'温度':>5} | 路段")
        print("  " + "-" * 90)
        for leg in legs:
            ec = leg.get('effective_capacity_kwh', 75.0)
            print(f"  {leg['leg']:>3} | {leg['distance_km']:>4.0f}km | "
                  f"{leg['soc_start']:>4.0f}%→{leg['soc_end']:>4.0f}% | "
                  f"{ec:>5.1f}kWh | "
                  f"{leg['energy_rate_kwh_100km']:>8.1f}    | "
                  f"{leg['avg_temp_C']:>4.0f}°C | {leg['segment']}")

        rates = [l['energy_rate_kwh_100km'] for l in legs if l['energy_rate_kwh_100km'] > 5]
        if rates:
            print(f"\n  📈 能耗率: {min(rates):.1f} ~ {max(rates):.1f} kWh/100km "
                  f"(avg {sum(rates)/len(rates):.1f})")
            print(f"     Tesla Model 3 EPA参考: 15-18 kWh/100km (25°C)")
            print(f"     低温实测参考: 22-30 kWh/100km (-20°C)")

    if evts:
        print(f"\n🔌 充电站:\n")
        for i, e in enumerate(evts):
            print(f"  Stop {i+1}: km={e['km']:>6.0f} | "
                  f"SOC {e['soc_before']:.0f}%→{e['soc_after']:.0f}% | "
                  f"{e['temp_C']:.0f}°C | {e['segment']}")

    print(f"\n✅ EPA COMPLIANCE: PURE UDDS, NO MODIFICATIONS")
    print("=" * 80)


if __name__ == "__main__":
    print("\n🚗🔋 EPA-ALIGNED DATASET GENERATOR v5 (Dual-Factor Physics)\n")
    data = generate()
    if data:
        fp, latest = save(data)
        summary(data)
        sz = os.path.getsize(fp) / (1024 * 1024)
        print(f"\n💾 {fp} ({sz:.1f}MB)")
        print(f"   {latest}")
        print("\n🚀 Ready for publication!")
    else:
        print("\n❌ Failed!")
