#!/bin/bash
# Setup and Run Script for Personal Loan Fraud Detection System

echo "=========================================="
echo "Personal Loan Fraud Detection System"
echo "Setup and Installation Script"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python3 --version

if [ $? -ne 0 ]; then
    echo "Error: Python 3 is not installed. Please install Python 3.10 or higher."
    exit 1
fi

echo ""
echo "=========================================="
echo "Step 1: Creating Virtual Environment"
echo "=========================================="
echo ""

# Create virtual environment
python3 -m venv venv

if [ $? -ne 0 ]; then
    echo "Error: Failed to create virtual environment."
    exit 1
fi

echo "✓ Virtual environment created successfully"

echo ""
echo "=========================================="
echo "Step 2: Activating Virtual Environment"
echo "=========================================="
echo ""

# Activate virtual environment
source venv/bin/activate

if [ $? -ne 0 ]; then
    echo "Error: Failed to activate virtual environment."
    exit 1
fi

echo "✓ Virtual environment activated"

echo ""
echo "=========================================="
echo "Step 3: Upgrading pip"
echo "=========================================="
echo ""

pip install --upgrade pip

echo ""
echo "=========================================="
echo "Step 4: Installing Dependencies"
echo "=========================================="
echo ""

pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "Error: Failed to install dependencies."
    exit 1
fi

echo ""
echo "✓ All dependencies installed successfully"

echo ""
echo "=========================================="
echo "Step 5: Generating Sample Data"
echo "=========================================="
echo ""

python3 generate_sample_data.py

if [ $? -ne 0 ]; then
    echo "Error: Failed to generate sample data."
    exit 1
fi

echo ""
echo "✓ Sample data generated successfully"

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To run the application:"
echo ""
echo "1. Activate the virtual environment (if not already activated):"
echo "   source venv/bin/activate"
echo ""
echo "2. Run the Streamlit app:"
echo "   python -m streamlit run app/streamlit_app.py"
echo ""
echo "3. The application will open in your default web browser"
echo "   at http://localhost:8501"
echo ""
echo "=========================================="
echo ""
echo "For more information, see README.md"
echo ""
