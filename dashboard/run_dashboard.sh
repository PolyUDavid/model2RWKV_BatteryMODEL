#!/bin/bash
# 🔋 Model 2 Dashboard启动脚本
# All-Weather Virtual Battery Sensor

echo "════════════════════════════════════════════════════════════"
echo "🔋 Model 2: Virtual Battery Sensor Dashboard"
echo "════════════════════════════════════════════════════════════"
echo ""

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found! Please install Python 3.8+"
    exit 1
fi

echo "✅ Python3 found: $(python3 --version)"
echo ""

# 检查依赖
echo "📦 Checking dependencies..."

missing_deps=0

# 检查核心依赖
for package in streamlit fastapi uvicorn plotly pandas numpy torch; do
    if ! python3 -c "import $package" 2>/dev/null; then
        echo "  ❌ $package not installed"
        missing_deps=$((missing_deps + 1))
    else
        echo "  ✅ $package installed"
    fi
done

echo ""

if [ $missing_deps -gt 0 ]; then
    echo "⚠️  Missing $missing_deps dependencies"
    echo ""
    echo "Installing dependencies..."
    pip3 install -r requirements_dashboard.txt
    echo ""
fi

# 检查API后端
echo "🔍 Checking API backend..."
API_PORT=8000
API_RUNNING=$(lsof -ti:$API_PORT 2>/dev/null)

if [ -z "$API_RUNNING" ]; then
    echo "  ⚠️  API not running, starting backend..."
    echo ""
    
    # 启动API后端（后台运行）
    cd "$(dirname "$0")"
    nohup python3 api/battery_api.py > api.log 2>&1 &
    API_PID=$!
    
    echo "  🚀 API started (PID: $API_PID)"
    echo "  📝 API logs: api.log"
    echo "  🌐 API URL: http://localhost:8000"
    echo ""
    
    # 等待API启动
    echo "  ⏳ Waiting for API to start..."
    sleep 3
    
    # 验证API
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "  ✅ API is healthy!"
    else
        echo "  ⚠️  API health check failed, but continuing..."
    fi
else
    echo "  ✅ API already running (PID: $API_RUNNING)"
fi

echo ""
echo "════════════════════════════════════════════════════════════"
echo "🚀 Starting Dashboard..."
echo "════════════════════════════════════════════════════════════"
echo ""

# 启动Streamlit Dashboard
streamlit run dashboard_model2.py \
    --server.port 8501 \
    --server.address localhost \
    --theme.base dark \
    --theme.primaryColor "#667eea" \
    --theme.backgroundColor "#0e1117" \
    --theme.secondaryBackgroundColor "#1e1e1e"

echo ""
echo "════════════════════════════════════════════════════════════"
echo "👋 Dashboard closed"
echo "════════════════════════════════════════════════════════════"
echo ""

# 询问是否停止API
read -p "❓ Stop API backend? [y/N]: " stop_api

if [[ $stop_api =~ ^[Yy]$ ]]; then
    if [ ! -z "$API_PID" ]; then
        echo "🛑 Stopping API (PID: $API_PID)..."
        kill $API_PID 2>/dev/null
        echo "✅ API stopped"
    elif [ ! -z "$API_RUNNING" ]; then
        echo "🛑 Stopping API (PID: $API_RUNNING)..."
        kill $API_RUNNING 2>/dev/null
        echo "✅ API stopped"
    fi
else
    echo "ℹ️  API still running at http://localhost:8000"
    echo "   To stop manually: kill $(lsof -ti:8000)"
fi

echo ""
echo "✨ Thank you for using Model 2 Dashboard!"
echo ""
