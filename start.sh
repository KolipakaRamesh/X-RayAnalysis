#!/bin/bash
# Quick Start Script for X-Ray Vision AI (Linux/Mac)

echo "============================================================"
echo "X-Ray Vision AI - Quick Start"
echo "============================================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo ""
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo ""

# Run tests
echo "Running tests..."
python tests/test_system.py
echo ""

# Start the server
echo "============================================================"
echo "Starting Flask server..."
echo "============================================================"
echo ""
echo "The web interface will be available at:"
echo "http://localhost:5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python app.py
