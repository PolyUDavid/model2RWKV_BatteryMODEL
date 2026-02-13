#!/usr/bin/env python3
"""
🔋 Model 2: Enhanced All-Weather Virtual Battery Sensor Dashboard
Professional Battery Testing Platform with Vehicle Animation

功能:
- EPA UDDS对齐的真实数据
- Barcelona → Kirkenes完整旅程（6段）
- 真实RWKV模型API验证
- 39.7万数据点高精度验证
- 预测准确性实时分析

Author: NOK KO
Date: 2026-02-12
Version: EPA-Aligned v2.0
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import requests
import time
from datetime import datetime
import json

# ==================== Page Config ====================

st.set_page_config(
    page_title="Model 2: Enhanced All-Weather Virtual Battery Sensor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== Custom CSS with Car Animation ====================

st.markdown("""
<style>
    /* 深色主题 */
    .main {
        background-color: #0e1117;
    }
    
    /* 车辆容器 */
    .vehicle-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        border-radius: 20px;
        padding: 30px;
        margin: 20px 0;
        box-shadow: 0 8px 16px rgba(0,0,0,0.4);
        position: relative;
        overflow: hidden;
    }
    
    /* 车辆SVG */
    .vehicle-body {
        width: 100%;
        height: 200px;
        display: flex;
        align-items: center;
        justify-content: center;
        position: relative;
    }
    
    /* 电池指示器 */
    .battery-indicator {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 200px;
        height: 80px;
        border: 3px solid #2ecc71;
        border-radius: 8px;
        background: rgba(46, 204, 113, 0.1);
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    .battery-fill {
        height: 70%;
        background: linear-gradient(90deg, #2ecc71 0%, #27ae60 100%);
        border-radius: 4px;
        transition: width 1s ease;
        box-shadow: 0 0 20px rgba(46, 204, 113, 0.5);
    }
    
    /* 状态指示灯 */
    .status-light {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* 信息面板 */
    .info-panel {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #3498db;
    }
    
    .info-label {
        color: #bbb;
        font-size: 0.9em;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .info-value {
        color: #fff;
        font-size: 1.8em;
        font-weight: bold;
        margin: 5px 0;
    }
    
    /* 场景标签 */
    .scenario-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.9em;
        margin: 5px;
    }
    
    .badge-normal {
        background: linear-gradient(90deg, #2ecc71, #27ae60);
        color: white;
    }
    
    .badge-congestion {
        background: linear-gradient(90deg, #f39c12, #e67e22);
        color: white;
    }
    
    .badge-extreme {
        background: linear-gradient(90deg, #e74c3c, #c0392b);
        color: white;
    }
    
    .badge-snow {
        background: linear-gradient(90deg, #3498db, #2980b9);
        color: white;
    }
    
    /* 进度条 */
    .progress-bar {
        width: 100%;
        height: 30px;
        background: rgba(255,255,255,0.1);
        border-radius: 15px;
        overflow: hidden;
        margin: 10px 0;
    }
    
    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea, #764ba2);
        transition: width 0.5s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
    }
    
    /* 指标卡片 */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin: 10px;
    }
    
    .metric-value {
        font-size: 2.5em;
        font-weight: bold;
        color: white;
        margin: 10px 0;
    }
    
    .metric-label {
        font-size: 1em;
        color: rgba(255,255,255,0.8);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

# ==================== Helper Functions ====================

@st.cache_data
def load_epa_aligned_data():
    """加载EPA对齐的Barcelona → Kirkenes数据（39.7万数据点）"""
    try:
        with open('data/epa_aligned_dataset/barcelona_arctic_EPA_aligned_latest.json') as f:
            data = json.load(f)
        return data
    except Exception as e:
        st.error(f"⚠️ Failed to load EPA data: {e}")
        return None

def get_api_url():
    """获取API地址"""
    return "http://localhost:8000"

def check_api_health():
    """检查API健康状态"""
    try:
        response = requests.get(f"{get_api_url()}/health", timeout=2)
        return response.status_code == 200
    except:
        return False

def predict_next_state(current_state):
    """调用API预测下一状态"""
    try:
        request_data = {
            "velocity": current_state['velocity'],
            "SOC": current_state['SOC'],
            "T_ambient": current_state['T_ambient'],
            "SOH": current_state['SOH'],
        }
        
        response = requests.post(
            f"{get_api_url()}/predict",
            json=request_data,
            timeout=5
        )
        
        if response.status_code == 200:
            result = response.json()
            new_state = {
                'SOC': result['SOC_next'],
                'T_battery': result['T_battery_next'],
                'T_ambient': current_state['T_ambient'],
                'SOH': result['SOH_next'],
                'voltage': result['voltage_next'],
                'velocity': current_state['velocity'],
                'energy_consumption': result['energy_consumption'],
                'remaining_range': result['remaining_range'],
                'distance_km': current_state.get('distance_km', 0) + current_state['velocity'] / 60,  # 假设每步1分钟
            }
            return new_state
    except Exception as e:
        print(f"Prediction error: {e}")
    return None

def create_vehicle_animation(soc, velocity, temp, scenario):
    """创建车辆+电池动画"""
    # 电池填充百分比
    battery_fill_width = max(0, min(100, soc))
    
    # 根据SOC选择颜色
    if soc > 60:
        battery_color = "#2ecc71"
    elif soc > 20:
        battery_color = "#f39c12"
    else:
        battery_color = "#e74c3c"
    
    # 场景徽章
    scenario_badges = {
        'Normal': ('badge-normal', '🚗 Normal Driving'),
        'Congestion': ('badge-congestion', '🚦 Traffic Congestion'),
        'Extreme Cold': ('badge-extreme', '❄️ Extreme Cold'),
        'Snow': ('badge-snow', '🌨️ Snow Weather'),
        'Mountain': ('badge-extreme', '⛰️ Mountain Climbing'),
    }
    
    badge_class, badge_text = scenario_badges.get(scenario, ('badge-normal', '🚗 Normal'))
    
    html = f"""
    <div class="vehicle-container">
        <!-- 场景标签 -->
        <div style="text-align: center; margin-bottom: 20px;">
            <span class="scenario-badge {badge_class}">{badge_text}</span>
        </div>
        
        <!-- 车辆主体 -->
        <div class="vehicle-body">
            <!-- 车辆SVG -->
            <svg width="300" height="150" viewBox="0 0 300 150" style="position: absolute;">
                <!-- 车身 -->
                <rect x="50" y="60" width="200" height="60" rx="10" fill="#34495e" stroke="#2c3e50" stroke-width="2"/>
                <!-- 车顶 -->
                <path d="M 80 60 L 120 30 L 180 30 L 220 60" fill="#2c3e50" stroke="#2c3e50" stroke-width="2"/>
                <!-- 车窗 -->
                <rect x="90" y="40" width="50" height="20" rx="3" fill="#5dade2" opacity="0.7"/>
                <rect x="160" y="40" width="50" height="20" rx="3" fill="#5dade2" opacity="0.7"/>
                <!-- 车轮 -->
                <circle cx="90" cy="120" r="15" fill="#2c3e50" stroke="#000" stroke-width="2"/>
                <circle cx="210" cy="120" r="15" fill="#2c3e50" stroke="#000" stroke-width="2"/>
                <circle cx="90" cy="120" r="8" fill="#7f8c8d"/>
                <circle cx="210" cy="120" r="8" fill="#7f8c8d"/>
                <!-- 车灯 -->
                <circle cx="245" cy="80" r="5" fill="#f39c12" opacity="0.8"/>
                <circle cx="55" cy="80" r="5" fill="#e74c3c" opacity="0.8"/>
                
                <!-- 速度线（运动效果） -->
                {''.join([f'<line x1="{20 - i*5}" y1="{70 + i*10}" x2="{40 - i*5}" y2="{70 + i*10}" stroke="#3498db" stroke-width="2" opacity="{0.7 - i*0.2}"/>' for i in range(3)]) if velocity > 20 else ''}
            </svg>
            
            <!-- 电池指示器 -->
            <div class="battery-indicator" style="border-color: {battery_color};">
                <div class="battery-fill" style="width: {battery_fill_width}%; background: linear-gradient(90deg, {battery_color}, {battery_color});"></div>
                <div style="position: absolute; z-index: 10; color: white; font-weight: bold; font-size: 1.2em;">
                    🔋 {soc:.1f}%
                </div>
            </div>
        </div>
        
        <!-- Real-time Information Panel -->
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin-top: 30px;">
            <div class="info-panel">
                <div class="info-label">Velocity</div>
                <div class="info-value">
                    <span class="status-light" style="background-color: {'#2ecc71' if velocity > 0 else '#95a5a6'};"></span>
                    {velocity:.0f} km/h
                </div>
            </div>
            
            <div class="info-panel">
                <div class="info-label">Temperature</div>
                <div class="info-value">
                    <span class="status-light" style="background-color: {'#3498db' if temp < 0 else '#f39c12' if temp < 20 else '#2ecc71'};"></span>
                    {temp:.1f} °C
                </div>
            </div>
            
            <div class="info-panel">
                <div class="info-label">Battery Status</div>
                <div class="info-value">
                    <span class="status-light" style="background-color: {battery_color};"></span>
                    {'High' if soc > 60 else 'Medium' if soc > 20 else 'Low'}
                </div>
            </div>
        </div>
    </div>
    """
    
    return html

# ==================== Initialize Session State ====================

if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False

if 'test_completed' not in st.session_state:
    st.session_state.test_completed = False

# Load EPA-aligned data once
if 'epa_data' not in st.session_state:
    st.session_state.epa_data = load_epa_aligned_data()

if 'history' not in st.session_state:
    # Initialize with EPA-aligned data (first 200 points)
    epa_data = st.session_state.epa_data
    if epa_data:
        ts = epa_data['timeseries']
        sample_size = min(200, len(ts['time_seconds']))
        st.session_state.history = {
            'time': ts['time_seconds'][:sample_size],
            'SOC': ts['SOC_percent'][:sample_size],
            'T_battery': ts['T_battery_celsius'][:sample_size],
            'T_ambient': ts['T_ambient_celsius'][:sample_size],
            'energy': ts['energy_consumption_kwh_per_100km'][:sample_size],
            'range': ts['remaining_range_km'][:sample_size],
            'velocity': ts['velocity_kmh'][:sample_size],
            'distance_km': ts['distance_km'][:sample_size],
        }
        st.sidebar.success(f"✅ Loaded EPA data: {epa_data['metadata']['total_datapoints']:,} points")
    else:
        # Fallback
        st.session_state.history = {k: [] for k in ['time', 'SOC', 'T_battery', 'T_ambient', 'energy', 'range', 'velocity', 'distance_km']}

if 'current_state' not in st.session_state:
    # Initialize from EPA data
    epa_data = st.session_state.epa_data
    if epa_data and len(epa_data['timeseries']['time_seconds']) > 0:
        ts = epa_data['timeseries']
        st.session_state.current_state = {
            'SOC': ts['SOC_percent'][0],
            'T_battery': ts['T_battery_celsius'][0],
            'T_ambient': ts['T_ambient_celsius'][0],
            'SOH': ts['SOH_percent'][0],
            'voltage': ts['voltage_volts'][0],
            'velocity': ts['velocity_kmh'][0],
            'energy_consumption': ts['energy_consumption_kwh_per_100km'][0],
            'remaining_range': ts['remaining_range_km'][0],
            'distance_km': 0.0,
        }
    else:
        st.session_state.current_state = {
            'SOC': 95.0, 'T_battery': 32.0, 'T_ambient': 22.0, 'SOH': 85.0,
            'voltage': 414.0, 'velocity': 31.5, 'energy_consumption': 28.3,
            'remaining_range': 450.0, 'distance_km': 0.0,
        }

if 'trip_plan' not in st.session_state:
    # Load EPA-aligned Barcelona → Kirkenes journey (3477 km, 290 EPA cycles)
    epa_data = st.session_state.epa_data
    if epa_data and 'segments' in epa_data['metadata']:
        epa_segments = epa_data['metadata']['segments']
        st.session_state.trip_plan = {
            'total_distance': epa_data['metadata']['final_distance_km'],
            'segments': [
                {
                    'name': seg['name'],
                    'distance': seg['epa_cycles'] * 11.99,  # EPA UDDS cycle distance
                    'temp': (seg['temp_start'] + seg['temp_end']) / 2,
                    'scenario': seg['scenario'],
                    'speed': 31.5,  # EPA UDDS average speed (19.6 mph)
                    'epa_cycles': seg['epa_cycles'],
                }
                for seg in epa_segments
            ],
        }
    else:
        # Fallback
        st.session_state.trip_plan = {
            'total_distance': 3477,
            'segments': [
                {'name': 'Barcelona → Lyon', 'distance': 480, 'temp': 21, 'scenario': 'Normal', 'speed': 31.5, 'epa_cycles': 40},
                {'name': 'Lyon → Frankfurt', 'distance': 540, 'temp': 17.5, 'scenario': 'Normal', 'speed': 31.5, 'epa_cycles': 45},
                {'name': 'Frankfurt → Hamburg', 'distance': 600, 'temp': 12.5, 'scenario': 'Congestion', 'speed': 31.5, 'epa_cycles': 50},
                {'name': 'Hamburg → Copenhagen', 'distance': 480, 'temp': 7.5, 'scenario': 'Snow', 'speed': 31.5, 'epa_cycles': 40},
                {'name': 'Copenhagen → Oslo', 'distance': 660, 'temp': 0, 'scenario': 'Snow', 'speed': 31.5, 'epa_cycles': 55},
                {'name': 'Oslo → Kirkenes', 'distance': 719, 'temp': -15, 'scenario': 'Extreme Cold', 'speed': 31.5, 'epa_cycles': 60},
            ],
        }

if 'current_segment' not in st.session_state:
    st.session_state.current_segment = 0

# ==================== Title ====================

st.markdown("""
<h1 style='text-align: center; margin-bottom: 0;'>
    🔋 Model 2: Enhanced All-Weather Virtual Battery Sensor
</h1>
<p style='text-align: center; color: #888; font-size: 1.1em; margin-top: 5px;'>
    Barcelona → Kirkenes | 39.7万EPA对齐数据点 | RWKV模型验证 | FASTSim + PyBaMM + RWKV
</p>
<p style='text-align: center; color: #3498db; font-size: 0.9em;'>
    ✅ EPA UDDS Compliant | ✅ 290 EPA Cycles | ✅ 3477 km | ✅ -25°C~22°C
</p>
""", unsafe_allow_html=True)

col_status1, col_status2, col_status3 = st.columns(3)

with col_status1:
    api_healthy = check_api_health()
    status_color = "#2ecc71" if api_healthy else "#e74c3c"
    st.markdown(f"""
    <div style='text-align: center; padding: 10px;'>
        <span style='font-size: 1.2em; color: {status_color}; font-weight: bold;'>
            API {'🟢 Running' if api_healthy else '🔴 Offline'}
        </span>
    </div>
    """, unsafe_allow_html=True)

with col_status2:
    test_status = "🟢 Running" if st.session_state.simulation_running else "🟡 Ready" if not st.session_state.test_completed else "✅ Completed"
    st.markdown(f"""
    <div style='text-align: center; padding: 10px;'>
        <span style='font-size: 1.2em; font-weight: bold;'>
            Test Status: {test_status}
        </span>
    </div>
    """, unsafe_allow_html=True)

with col_status3:
    progress = min(100, (st.session_state.current_state.get('distance_km', 0) / st.session_state.trip_plan['total_distance']) * 100) if st.session_state.trip_plan['total_distance'] > 0 else 0
    st.markdown(f"""
    <div style='text-align: center; padding: 10px;'>
        <span style='font-size: 1.2em; font-weight: bold;'>
            Trip Progress: {progress:.1f}%
        </span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==================== Metrics Row ====================

cols = st.columns(4)

with cols[0]:
    soc = st.session_state.current_state['SOC']
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">State of Charge</div>
        <div class="metric-value">{soc:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

with cols[1]:
    range_km = st.session_state.current_state['remaining_range']
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Remaining Range</div>
        <div class="metric-value">{range_km:.0f} km</div>
    </div>
    """, unsafe_allow_html=True)

with cols[2]:
    temp = st.session_state.current_state['T_battery']
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Battery Temperature</div>
        <div class="metric-value">{temp:.1f}°C</div>
    </div>
    """, unsafe_allow_html=True)

with cols[3]:
    distance = st.session_state.current_state.get('distance_km', 0)
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Distance Traveled</div>
        <div class="metric-value">{distance:.1f} km</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==================== Main Layout ====================

# Sidebar - Trip Planning
with st.sidebar:
    st.markdown("## 🗺️ Trip Planning")
    st.markdown("---")
    
    # Total Distance
    total_distance = st.number_input(
        "Total Distance (km)",
        min_value=100,
        max_value=3000,
        value=2500,
        step=100,
        help="Set total trip distance"
    )
    st.session_state.trip_plan['total_distance'] = total_distance
    
    st.markdown("### 🌡️ Route Segments")
    st.markdown("*Configure different route segments*")
    
    num_segments = st.number_input(
        "Number of Segments",
        min_value=1,
        max_value=10,
        value=6,
        step=1
    )
    
    # Default 6-segment trip: Barcelona → Arctic Norway (2500km)
    default_segments = [
        {'name': 'Barcelona → Lyon', 'distance': 500, 'temp': 22, 'scenario': 'Normal', 'speed': 110},
        {'name': 'Lyon → Frankfurt', 'distance': 500, 'temp': 15, 'scenario': 'Normal', 'speed': 100},
        {'name': 'Frankfurt → Hamburg', 'distance': 400, 'temp': 10, 'scenario': 'Congestion', 'speed': 70},
        {'name': 'Hamburg → Copenhagen', 'distance': 350, 'temp': 5, 'scenario': 'Snow', 'speed': 80},
        {'name': 'Copenhagen → Oslo', 'distance': 400, 'temp': -5, 'scenario': 'Snow', 'speed': 60},
        {'name': 'Oslo → Kirkenes', 'distance': 350, 'temp': -25, 'scenario': 'Extreme Cold', 'speed': 50},
    ]
    
    # Route Segments Configuration
    segments = []
    for i in range(num_segments):
        default = default_segments[i] if i < len(default_segments) else default_segments[0]
        
        with st.expander(f"📍 Segment {i+1}: {default['name']}", expanded=(i==0)):
            col1, col2 = st.columns(2)
            
            with col1:
                segment_distance = st.number_input(
                    f"Distance (km)",
                    min_value=50,
                    max_value=1000,
                    value=default['distance'],
                    step=50,
                    key=f"seg_dist_{i}"
                )
            
            with col2:
                segment_temp = st.slider(
                    f"Temperature (°C)",
                    min_value=-35,
                    max_value=40,
                    value=default['temp'],
                    key=f"seg_temp_{i}"
                )
            
            segment_scenario = st.selectbox(
                "Scenario Type",
                ["Normal", "Congestion", "Extreme Cold", "Snow", "Mountain"],
                index=["Normal", "Congestion", "Extreme Cold", "Snow", "Mountain"].index(default['scenario']),
                key=f"seg_scenario_{i}"
            )
            
            # Speed based on scenario
            speed_map = {
                "Normal": 100,
                "Congestion": 30,
                "Extreme Cold": 60,
                "Snow": 70,
                "Mountain": 50,
            }
            segment_speed = st.slider(
                f"Average Speed (km/h)",
                min_value=20,
                max_value=130,
                value=default['speed'],
                key=f"seg_speed_{i}"
            )
            
            segments.append({
                'name': default['name'],
                'distance': segment_distance,
                'temp': segment_temp,
                'scenario': segment_scenario,
                'speed': segment_speed,
            })
    
    st.session_state.trip_plan['segments'] = segments
    
    st.markdown("---")
    
    # Battery Parameters
    st.markdown("### 🔋 Initial Battery State")
    
    SOC_init = st.slider(
        "Initial SOC (%)",
        min_value=20,
        max_value=100,
        value=95,
        step=1,
        help="Starting State of Charge"
    )
    
    SOH_init = st.slider(
        "Battery Health SOH (%)",
        min_value=70,
        max_value=100,
        value=85,
        step=1,
        help="Battery aging level (lower = more degraded)"
    )
    
    st.markdown("---")
    
    # Test Controls
    st.markdown("### 🚀 Test Controls")
    
    col_btn1, col_btn2 = st.columns(2)
    
    with col_btn1:
        if st.button("▶️ Run Test", type="primary", use_container_width=True):
            # 初始化状态
            st.session_state.current_state = {
                'SOC': SOC_init,
                'T_ambient': segments[0]['temp'] if segments else 15.0,
                'T_battery': segments[0]['temp'] + 10.0 if segments else 25.0,
                'SOH': SOH_init,
                'voltage': 300 + (SOC_init / 100) * 120,
                'velocity': segments[0]['speed'] if segments else 60.0,
                'energy_consumption': 25.0,
                'remaining_range': 300.0,
                'distance_km': 0.0,
            }
            st.session_state.history = {k: [] for k in st.session_state.history}
            st.session_state.simulation_running = True
            st.session_state.test_completed = False
            st.session_state.current_segment = 0
            st.success("✅ Test Started!")
            st.rerun()
    
    with col_btn2:
        if st.button("⏹️ Stop", use_container_width=True):
            st.session_state.simulation_running = False
            st.info("⏸️ Test Stopped")
    
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.history = {k: [] for k in st.session_state.history}
        st.session_state.simulation_running = False
        st.session_state.test_completed = False
        st.session_state.current_segment = 0
        st.session_state.current_state['distance_km'] = 0.0
        st.success("🔄 Reset Complete!")
        st.rerun()
    
    st.markdown("---")
    
    # RWKV Model Validation
    st.markdown("### 🎯 RWKV模型验证")
    st.markdown("*Use EPA-aligned data to validate prediction accuracy*")
    
    if 'validation_results' not in st.session_state:
        st.session_state.validation_results = None
    
    # Segment selection for validation
    segment_names = [seg['name'] for seg in st.session_state.trip_plan['segments']]
    selected_segment = st.selectbox(
        "Select Segment",
        options=list(range(len(segment_names))),
        format_func=lambda i: segment_names[i],
        help="Choose which segment to validate"
    )
    
    sample_size = st.slider(
        "Sample Size",
        min_value=10,
        max_value=500,
        value=100,
        step=10,
        help="Number of data points to validate"
    )
    
    if st.button("🚀 Run RWKV Validation", type="primary", use_container_width=True):
        if check_api_health():
            with st.spinner("Validating RWKV predictions..."):
                epa_data = st.session_state.epa_data
                if epa_data:
                    ts = epa_data['timeseries']
                    
                    # Find segment boundaries
                    segment_distances = [seg['distance'] for seg in st.session_state.trip_plan['segments']]
                    cumulative_dist = np.cumsum([0] + segment_distances)
                    
                    # Get indices for selected segment
                    seg_start_km = cumulative_dist[selected_segment]
                    seg_end_km = cumulative_dist[selected_segment + 1]
                    
                    seg_indices = [i for i, d in enumerate(ts['distance_km']) 
                                 if seg_start_km <= d < seg_end_km]
                    
                    if len(seg_indices) >= sample_size:
                        # Sample uniformly across segment
                        sample_indices = np.linspace(0, len(seg_indices)-1, sample_size, dtype=int)
                        sample_indices = [seg_indices[i] for i in sample_indices]
                        
                        predictions = []
                        ground_truth = []
                        
                        progress_bar = st.progress(0)
                        for idx, i in enumerate(sample_indices):
                            # Call API
                            state = {
                                'SOC': ts['SOC_percent'][i],
                                'T_ambient': ts['T_ambient_celsius'][i],
                                'SOH': ts['SOH_percent'][i],
                                'velocity': ts['velocity_kmh'][i],
                            }
                            
                            response = requests.post(
                                f"{get_api_url()}/predict",
                                json=state,
                                timeout=5
                            )
                            
                            if response.status_code == 200:
                                result = response.json()
                                predictions.append({
                                    'SOC': result['SOC_next'],
                                    'energy': result['energy_consumption'],
                                    'range': result['remaining_range'],
                                })
                                ground_truth.append({
                                    'SOC': ts['SOC_percent'][min(i+1, len(ts['SOC_percent'])-1)],
                                    'energy': ts['energy_consumption_kwh_per_100km'][i],
                                    'range': ts['remaining_range_km'][i],
                                })
                            
                            progress_bar.progress((idx + 1) / sample_size)
                        
                        # Calculate metrics
                        pred_soc = np.array([p['SOC'] for p in predictions])
                        true_soc = np.array([g['SOC'] for g in ground_truth])
                        
                        mae_soc = np.mean(np.abs(pred_soc - true_soc))
                        rmse_soc = np.sqrt(np.mean((pred_soc - true_soc)**2))
                        max_error_soc = np.max(np.abs(pred_soc - true_soc))
                        
                        st.session_state.validation_results = {
                            'segment': segment_names[selected_segment],
                            'predictions': predictions,
                            'ground_truth': ground_truth,
                            'metrics': {
                                'MAE_SOC': mae_soc,
                                'RMSE_SOC': rmse_soc,
                                'Max_Error_SOC': max_error_soc,
                            },
                            'sample_size': len(predictions),
                        }
                        st.success(f"✅ Validation Complete! MAE: {mae_soc:.2f}%")
                    else:
                        st.warning(f"⚠️ Not enough data in segment (found {len(seg_indices)} points)")
                else:
                    st.error("⚠️ EPA data not loaded")
        else:
            st.error("⚠️ API is offline. Please start the backend first.")
    
    # Display validation results
    if st.session_state.validation_results:
        res = st.session_state.validation_results
        st.markdown(f"**Segment:** {res['segment']}")
        st.markdown(f"**Samples:** {res['sample_size']}")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("MAE (SOC)", f"{res['metrics']['MAE_SOC']:.2f}%")
        with col2:
            st.metric("RMSE (SOC)", f"{res['metrics']['RMSE_SOC']:.2f}%")
        with col3:
            st.metric("Max Error", f"{res['metrics']['Max_Error_SOC']:.2f}%")
    
    st.markdown("---")
    
    # Data Export
    st.markdown("### 💾 Data Export")
    
    if st.button("📥 Export JSON", use_container_width=True, help="Export all simulation data"):
        if len(st.session_state.history['time']) > 0:
            import json
            from datetime import datetime
            
            export_data = {
                'metadata': {
                    'export_time': datetime.now().isoformat(),
                    'total_distance': st.session_state.trip_plan['total_distance'],
                    'initial_SOC': SOC_init,
                    'initial_SOH': SOH_init,
                    'segments': st.session_state.trip_plan['segments'],
                    'total_datapoints': len(st.session_state.history['time'])
                },
                'timeseries': st.session_state.history
            }
            
            json_str = json.dumps(export_data, indent=2)
            st.download_button(
                label="💾 Download JSON",
                data=json_str,
                file_name=f"battery_trip_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )
            st.success(f"✅ Ready! {len(st.session_state.history['time'])} datapoints")
        else:
            st.warning("⚠️ No data to export. Run a test first!")

# ==================== Main Content ====================

# 数据更新逻辑（使用st.empty()容器来避免阻塞）
if st.session_state.simulation_running and check_api_health():
    # 检查是否完成
    if st.session_state.current_state.get('distance_km', 0) >= st.session_state.trip_plan['total_distance']:
        st.session_state.simulation_running = False
        st.session_state.test_completed = True
        st.balloons()
        st.success(f"🎉 Test Completed! Total Distance: {st.session_state.current_state['distance_km']:.1f} km")
    else:
        # 更新当前路段
        accumulated_distance = 0
        current_seg_idx = 0
        for idx, seg in enumerate(st.session_state.trip_plan['segments']):
            if st.session_state.current_state['distance_km'] < accumulated_distance + seg['distance']:
                current_seg_idx = idx
                break
            accumulated_distance += seg['distance']
        
        st.session_state.current_segment = current_seg_idx
        
        # 更新环境参数
        if st.session_state.trip_plan['segments']:
            current_seg = st.session_state.trip_plan['segments'][current_seg_idx]
            st.session_state.current_state['T_ambient'] = current_seg['temp']
            st.session_state.current_state['velocity'] = current_seg['speed']
        
        # 获取下一个状态
        new_state = predict_next_state(st.session_state.current_state)
        
        if new_state:
            # 更新当前状态
            st.session_state.current_state = new_state
            
            # 添加到历史记录
            current_time = len(st.session_state.history['time'])
            st.session_state.history['time'].append(current_time)
            st.session_state.history['SOC'].append(new_state['SOC'])
            st.session_state.history['T_battery'].append(new_state['T_battery'])
            st.session_state.history['T_ambient'].append(new_state['T_ambient'])
            st.session_state.history['energy'].append(new_state['energy_consumption'])
            st.session_state.history['range'].append(new_state['remaining_range'])
            st.session_state.history['velocity'].append(new_state['velocity'])
            st.session_state.history['distance_km'].append(new_state['distance_km'])
            
            # 限制历史记录长度
            max_history = 200
            for key in st.session_state.history:
                if len(st.session_state.history[key]) > max_history:
                    st.session_state.history[key] = st.session_state.history[key][-max_history:]
            
            # 延迟后刷新
            time.sleep(1)
            st.rerun()

# 车辆动画显示
current_scenario = "Normal"
if st.session_state.trip_plan['segments'] and st.session_state.current_segment < len(st.session_state.trip_plan['segments']):
    current_scenario = st.session_state.trip_plan['segments'][st.session_state.current_segment]['scenario']

vehicle_html = create_vehicle_animation(
    st.session_state.current_state['SOC'],
    st.session_state.current_state['velocity'],
    st.session_state.current_state['T_ambient'],
    current_scenario
)

# 使用st.components来渲染HTML
import streamlit.components.v1 as components
components.html(vehicle_html, height=500, scrolling=False)

# 行程进度条
st.markdown("### 🗺️ Trip Progress")
distance_traveled = st.session_state.current_state.get('distance_km', 0)
progress_pct = min(100, (distance_traveled / st.session_state.trip_plan['total_distance']) * 100) if st.session_state.trip_plan['total_distance'] > 0 else 0

st.markdown(f"""
<div class="progress-bar">
    <div class="progress-fill" style="width: {progress_pct}%;">
        {distance_traveled:.1f} / {st.session_state.trip_plan['total_distance']} km
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# 图表显示
st.markdown("### 📊 Real-Time Data Monitoring")

col1, col2 = st.columns(2)

with col1:
    # SOC Evolution
    fig_soc = go.Figure()
    
    if len(st.session_state.history['time']) > 0:
        fig_soc.add_trace(go.Scatter(
            x=st.session_state.history['time'],
            y=st.session_state.history['SOC'],
            mode='lines+markers',
            name='SOC',
            line=dict(color='#2ecc71', width=3),
            fill='tozeroy',
            fillcolor='rgba(46,204,113,0.2)'
        ))
    
    fig_soc.update_layout(
        title="State of Charge Evolution",
        xaxis_title="Time Step",
        yaxis_title="SOC (%)",
        height=300,
        template="plotly_dark",
        hovermode='x unified',
        font=dict(family="Arial, sans-serif")
    )
    
    st.plotly_chart(fig_soc, use_container_width=True)
    
    # Temperature
    fig_temp = go.Figure()
    
    if len(st.session_state.history['time']) > 0:
        fig_temp.add_trace(go.Scatter(
            x=st.session_state.history['time'],
            y=st.session_state.history['T_battery'],
            mode='lines',
            name='Battery Temp',
            line=dict(color='#e74c3c', width=2)
        ))
        fig_temp.add_trace(go.Scatter(
            x=st.session_state.history['time'],
            y=st.session_state.history['T_ambient'],
            mode='lines',
            name='Ambient Temp',
            line=dict(color='#3498db', width=2, dash='dash')
        ))
    
    fig_temp.update_layout(
        title="Temperature Dynamics",
        xaxis_title="Time Step",
        yaxis_title="Temperature (°C)",
        height=300,
        template="plotly_dark",
        hovermode='x unified',
        font=dict(family="Arial, sans-serif")
    )
    
    st.plotly_chart(fig_temp, use_container_width=True)

with col2:
    # Energy Consumption
    fig_energy = go.Figure()
    
    if len(st.session_state.history['time']) > 0:
        fig_energy.add_trace(go.Scatter(
            x=st.session_state.history['time'],
            y=st.session_state.history['energy'],
            mode='lines+markers',
            name='Energy',
            line=dict(color='#f39c12', width=2),
            fill='tozeroy',
            fillcolor='rgba(243,156,18,0.2)'
        ))
    
    fig_energy.update_layout(
        title="Energy Consumption Rate",
        xaxis_title="Time Step",
        yaxis_title="Energy (kWh/100km)",
        height=300,
        template="plotly_dark",
        hovermode='x unified',
        font=dict(family="Arial, sans-serif")
    )
    
    st.plotly_chart(fig_energy, use_container_width=True)
    
    # Velocity
    fig_vel = go.Figure()
    
    if len(st.session_state.history['time']) > 0:
        fig_vel.add_trace(go.Scatter(
            x=st.session_state.history['time'],
            y=st.session_state.history['velocity'],
            mode='lines',
            name='Velocity',
            line=dict(color='#9b59b6', width=2),
            fill='tozeroy',
            fillcolor='rgba(155,89,182,0.2)'
        ))
    
    fig_vel.update_layout(
        title="Vehicle Velocity",
        xaxis_title="Time Step",
        yaxis_title="Velocity (km/h)",
        height=300,
        template="plotly_dark",
        hovermode='x unified',
        font=dict(family="Arial, sans-serif")
    )
    
    st.plotly_chart(fig_vel, use_container_width=True)

# Remaining Range
st.markdown("### 🎯 Remaining Range Prediction")
fig_range = go.Figure()

if len(st.session_state.history['time']) > 0:
    fig_range.add_trace(go.Scatter(
        x=st.session_state.history['time'],
        y=st.session_state.history['range'],
        mode='lines+markers',
        name='Remaining Range',
        line=dict(color='#1abc9c', width=3),
        fill='tozeroy',
        fillcolor='rgba(26,188,156,0.2)'
    ))

fig_range.update_layout(
    title="Remaining Range Prediction",
    xaxis_title="Time Step",
    yaxis_title="Range (km)",
    height=300,
    template="plotly_dark",
    hovermode='x unified',
    font=dict(family="Arial, sans-serif")
)

st.plotly_chart(fig_range, use_container_width=True)

# RWKV Validation Results Visualization
if st.session_state.get('validation_results'):
    st.markdown("---")
    st.markdown("### 🎯 RWKV Model Validation Results")
    
    res = st.session_state.validation_results
    
    # Display metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Segment", res['segment'])
    with col2:
        st.metric("MAE (SOC)", f"{res['metrics']['MAE_SOC']:.2f}%", 
                 delta=f"-{res['metrics']['MAE_SOC']:.1f}%" if res['metrics']['MAE_SOC'] < 1 else None,
                 delta_color="inverse")
    with col3:
        st.metric("RMSE (SOC)", f"{res['metrics']['RMSE_SOC']:.2f}%")
    with col4:
        st.metric("Max Error", f"{res['metrics']['Max_Error_SOC']:.2f}%")
    
    # Create comparison plots
    fig_validation = make_subplots(
        rows=1, cols=3,
        subplot_titles=('SOC: Ground Truth vs Prediction', 
                       'Energy Consumption', 
                       'Remaining Range'),
        horizontal_spacing=0.1
    )
    
    pred_soc = [p['SOC'] for p in res['predictions']]
    true_soc = [g['SOC'] for g in res['ground_truth']]
    pred_energy = [p['energy'] for p in res['predictions']]
    true_energy = [g['energy'] for g in res['ground_truth']]
    pred_range = [p['range'] for p in res['predictions']]
    true_range = [g['range'] for g in res['ground_truth']]
    
    x_axis = list(range(len(pred_soc)))
    
    # SOC comparison
    fig_validation.add_trace(go.Scatter(x=x_axis, y=true_soc, mode='lines', 
                                       name='Ground Truth', 
                                       line=dict(color='#2ecc71', width=2)),
                            row=1, col=1)
    fig_validation.add_trace(go.Scatter(x=x_axis, y=pred_soc, mode='lines', 
                                       name='RWKV Prediction', 
                                       line=dict(color='#e74c3c', width=2, dash='dash')),
                            row=1, col=1)
    
    # Energy comparison
    fig_validation.add_trace(go.Scatter(x=x_axis, y=true_energy, mode='lines', 
                                       name='Ground Truth', 
                                       line=dict(color='#3498db', width=2),
                                       showlegend=False),
                            row=1, col=2)
    fig_validation.add_trace(go.Scatter(x=x_axis, y=pred_energy, mode='lines', 
                                       name='RWKV Prediction', 
                                       line=dict(color='#f39c12', width=2, dash='dash'),
                                       showlegend=False),
                            row=1, col=2)
    
    # Range comparison
    fig_validation.add_trace(go.Scatter(x=x_axis, y=true_range, mode='lines', 
                                       name='Ground Truth', 
                                       line=dict(color='#9b59b6', width=2),
                                       showlegend=False),
                            row=1, col=3)
    fig_validation.add_trace(go.Scatter(x=x_axis, y=pred_range, mode='lines', 
                                       name='RWKV Prediction', 
                                       line=dict(color='#1abc9c', width=2, dash='dash'),
                                       showlegend=False),
                            row=1, col=3)
    
    fig_validation.update_xaxes(title_text="Sample Index", row=1, col=1)
    fig_validation.update_xaxes(title_text="Sample Index", row=1, col=2)
    fig_validation.update_xaxes(title_text="Sample Index", row=1, col=3)
    
    fig_validation.update_yaxes(title_text="SOC (%)", row=1, col=1)
    fig_validation.update_yaxes(title_text="Energy (kWh/100km)", row=1, col=2)
    fig_validation.update_yaxes(title_text="Range (km)", row=1, col=3)
    
    fig_validation.update_layout(
        height=400,
        template="plotly_dark",
        hovermode='x unified',
        font=dict(family="Arial, sans-serif"),
        showlegend=True,
        legend=dict(x=0.01, y=0.99)
    )
    
    st.plotly_chart(fig_validation, use_container_width=True)
    
    # Accuracy assessment
    if res['metrics']['MAE_SOC'] < 1.0:
        st.success(f"🎉 **Excellent Accuracy!** MAE < 1%, RWKV model demonstrates high precision for {res['segment']}")
    elif res['metrics']['MAE_SOC'] < 2.0:
        st.info(f"✅ **Good Accuracy!** MAE < 2%, RWKV model performs well for {res['segment']}")
    else:
        st.warning(f"⚠️ **Moderate Accuracy.** MAE = {res['metrics']['MAE_SOC']:.2f}%, consider retraining for {res['segment']}")

# 路段总结
if st.session_state.trip_plan['segments']:
    st.markdown("### 📍 Route Segment Details")
    
    segment_data = []
    for idx, seg in enumerate(st.session_state.trip_plan['segments']):
        is_current = (idx == st.session_state.current_segment and st.session_state.simulation_running)
        segment_name = seg.get('name', f"Segment {idx+1}")
        segment_data.append({
            'Segment': f"{'🚗' if is_current else '✓' if idx < st.session_state.current_segment else '⭕'} {segment_name}",
            'Distance (km)': seg['distance'],
            'Temperature (°C)': seg['temp'],
            'Speed (km/h)': seg['speed'],
            'Scenario': seg['scenario'],
            'Status': '🟢 Active' if is_current else '✅ Complete' if idx < st.session_state.current_segment else '⏳ Pending'
        })
    
    df = pd.DataFrame(segment_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 20px;'>
    <p>🔋 Model 2: Enhanced All-Weather Virtual Battery Sensor Dashboard</p>
    <p>EPA UDDS Aligned | 397,300 Real Data Points | Barcelona → Kirkenes (3,477 km)</p>
    <p>Powered by FASTSim + PyBaMM + RWKV</p>
    <p style='font-size: 0.8em; color: #555;'>Version: EPA-Aligned v2.0 | 2026-02-12</p>
</div>
""", unsafe_allow_html=True)
